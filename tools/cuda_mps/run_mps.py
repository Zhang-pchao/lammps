#!/usr/bin/env python3
"""Run one foreground launcher, optionally sharing one Slurm GPU via private CUDA MPS."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess as sp
import sys
import tempfile
import uuid


class Unavailable(RuntimeError):
    """The job does not qualify for a private control daemon."""


def query(*args):
    return sp.check_output(args, universal_newlines=True, timeout=10).strip()


def cuda_uuid():
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    value = (ctypes.c_ubyte * 16)()
    if (driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count))
            or count.value != 1 or driver.cuDeviceGetUuid(ctypes.byref(value), 0)):
        raise Unavailable("expected one CUDA device")
    return "GPU-" + str(uuid.UUID(bytes=bytes(value)))


def allocated_gpu(ranks):
    job = os.getenv("SLURM_JOB_ID", "")
    gpu = os.getenv("SLURM_JOB_GPUS", "")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not (job.isdigit() and gpu.isdigit() and visible and "," not in visible):
        raise Unavailable("requires one Slurm GPU and one visible CUDA device")
    info = query("scontrol", "show", "job", "-dd", job)
    tasks = re.search(r"\bNumTasks=(\d+)\b", info)
    if (not tasks or ranks > int(tasks[1]) or ranks > int(os.getenv("SLURM_NTASKS", "0"))
            or not re.search(r"\bNumNodes=1\b", info)
            or not re.search(r"\bUserId=\S+\(%d\)" % os.getuid(), info)
            or not re.search(r"\bJobId=%s\b" % job, info)
            or not re.search(r"\bJobState=RUNNING\b", info)
            or not re.search(r"\bGRES=gpu(?::[^:\s]+)?:1\(IDX:%s\)" % gpu, info)):
        raise Unavailable("unverified single-node GPU allocation or rank count")
    # Slurm's global index need not match either the CUDA or NVML ordinal.
    inventory = query("nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", inventory) or inventory != cuda_uuid():
        raise Unavailable("CUDA and NVML must agree on one visible GPU UUID")
    if query("nvidia-smi", "-i", inventory, "--query-compute-apps=pid", "--format=csv,noheader"):
        raise Unavailable("allocated GPU already has compute clients")
    return inventory


def select(mode, ranks, status):
    if any(k.startswith("CUDA_MPS_") for k in os.environ) or os.path.lexists("/tmp/nvidia-mps"):
        if mode == "auto":
            status.update(effective="external", reason="inherited MPS settings or endpoint")
            return None
        raise Unavailable("existing MPS settings or endpoint prevent a controlled comparison")
    if mode == "off":
        status.update(effective="off", reason="disabled")
        return None
    try:
        if ranks < 2:
            raise Unavailable("single rank")
        ctl = shutil.which("nvidia-cuda-mps-control")
        if not ctl or not shutil.which("nvidia-cuda-mps-server"):
            raise Unavailable("missing MPS tools")
        if "nvidia-cuda-mps" in query("ps", "-eo", "comm="):
            raise Unavailable("existing control daemon or server")
        status["uuid"] = allocated_gpu(ranks)
        return ctl
    except (Unavailable, OSError, sp.SubprocessError, ValueError, AttributeError) as exc:
        if mode == "on":
            raise
        status.update(effective="off", reason=str(exc))
        return None


def sample_clients(ctl, env, status, log):
    lines = sp.check_output([ctl], env=env, input="ps\n", universal_newlines=True, timeout=10)
    pids = set()
    for line in lines.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0].isdigit():
            if not fields[3].startswith("GPU-") or not status["uuid"].startswith(fields[3]):
                raise Unavailable("unexpected MPS client device")
            pids.add(int(fields[0]))
    if len(pids) > status["max_clients"]:
        status.update(max_clients=len(pids), client_pids=sorted(pids))
        (log / "clients.txt").write_text(lines)


def run_child(command, env, ctl, status, log, caught):
    if caught:
        return
    child = sp.Popen(command, env=env, start_new_session=True)
    checking = bool(ctl)
    while child.poll() is None:
        if caught:
            try:
                os.killpg(child.pid, caught[0])
            except ProcessLookupError:
                pass
            break
        if checking:
            try:
                sample_clients(ctl, env, status, log)
                checking = status["max_clients"] < status["ranks"]
            except (OSError, sp.SubprocessError, Unavailable) as exc:
                status["monitor_error"] = str(exc)
                checking = False
        try:
            child.wait(timeout=0.1 if checking else 0.5)
        except sp.TimeoutExpired:
            pass
    status["child_exit"] = child.wait()


def private_run(ctl, command, log, status, caught):
    logs = log / "mpslogs"
    logs.mkdir(mode=0o700)
    pipe = Path(tempfile.mkdtemp(prefix="job-mps-", dir="/tmp"))
    original = pipe.lstat()
    env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=str(pipe),
               CUDA_MPS_LOG_DIRECTORY=str(logs), CUDA_VISIBLE_DEVICES=status["uuid"])
    status.update(pipe=str(pipe), cleanup="failed")
    started = False
    try:
        sp.check_call([ctl, "-d"], env=env)
        started = True
        status.update(effective="private", reason="shared single GPU")
        run_child(command, env, ctl, status, log, caught)
    finally:
        now = pipe.lstat()
        if not os.path.samestat(original, now) or now.st_uid != os.getuid() or stat.S_IMODE(now.st_mode) != 0o700:
            raise RuntimeError("private pipe identity or permissions changed")
        if started:
            # Synchronous only for the service started here. Never force client shutdown.
            sp.run([ctl], env=env, input=b"quit\n", check=True)
            for path in pipe.iterdir():
                item = path.lstat()
                if item.st_uid == os.getuid() and (
                    stat.S_ISFIFO(item.st_mode) or stat.S_ISSOCK(item.st_mode)
                    or (path.name == "control_lock" and stat.S_ISREG(item.st_mode) and not item.st_size)
                ):
                    path.unlink()
        pipe.rmdir()
        status["cleanup"] = "ok"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("off", "auto", "on"), default="off")
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.ranks < 1 or len(args.command) < 2 or args.command[0] != "--":
        parser.error("provide positive --ranks and -- followed by a foreground command")
    log = args.log_dir.absolute()
    log.mkdir(mode=0o700)
    status = dict(requested=args.mode, effective="refused", reason="", ranks=args.ranks,
                  uuid=None, child_exit=None, cleanup="not-started", client_pids=[], max_clients=0)
    caught = []
    old = {s: signal.signal(s, lambda sig, frame: caught.append(sig))
           for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)}
    failed = False
    try:
        ctl = select(args.mode, args.ranks, status)
        if ctl:
            private_run(ctl, args.command[1:], log, status, caught)
            if status["max_clients"] != args.ranks:
                raise Unavailable("did not observe the expected number of concurrent MPS clients")
        else:
            run_child(args.command[1:], None, None, status, log, caught)
    except (RuntimeError, OSError, sp.SubprocessError, ValueError, AttributeError) as exc:
        failed = True
        status["error"] = str(exc)
        print("run_mps:", exc, file=sys.stderr)
    finally:
        (log / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        for sig, handler in old.items():
            signal.signal(sig, handler)
    rc = status["child_exit"]
    if caught:
        return 128 + caught[0]
    if rc:
        return rc if rc > 0 else 128 - rc
    return 125 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
