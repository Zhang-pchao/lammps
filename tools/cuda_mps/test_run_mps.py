"""Local tests with mocked Slurm, NVML and MPS control. No real daemon or GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_mps as run


GPU = "GPU-00000001-2222-3333-4444-555555555555"


class LaunchTest(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        use = self.stack.enter_context
        self.root = Path(use(tempfile.TemporaryDirectory(dir="."))).resolve()
        use(patch.dict(os.environ, dict(SLURM_JOB_ID="123", SLURM_NTASKS="16",
                                       SLURM_JOB_GPUS="3", CUDA_VISIBLE_DEVICES="0"), clear=True))
        self.control = []
        self.nclients = 4
        self.busy = False
        self.keep = False
        self.quit_failure = False
        self.allocation = ("JobId=123 UserId=test(%d) JobState=RUNNING\n"
                           "NumNodes=1 NumTasks=16 GRES=gpu:device:1(IDX:3)" % os.getuid())
        self.endpoint = use(patch.object(run.os.path, "lexists", return_value=False))
        self.tools = use(patch.object(run.shutil, "which", return_value="mock-ctl"))
        self.driver = use(patch.object(run, "cuda_uuid", return_value=GPU))
        self.probe = use(patch.object(run, "query", side_effect=self.query))
        self.start = use(patch.object(run.sp, "check_call", side_effect=self.start_daemon))
        use(patch.object(run.sp, "check_output", side_effect=self.clients))
        use(patch.object(run.sp, "run", side_effect=self.quit))
        make_dir = tempfile.mkdtemp
        use(patch.object(run.tempfile, "mkdtemp", side_effect=lambda **kw: make_dir(dir=self.root)))
        self.counter = 0

    def query(self, cmd, *args):
        if cmd == "scontrol":
            return self.allocation
        if cmd == "ps":
            return "bash\npython3"
        self.assertEqual(cmd, "nvidia-smi")
        if args[0] == "-i":
            return "123" if self.busy else ""
        return GPU

    def start_daemon(self, cmd, env):
        self.assertEqual(cmd, ["mock-ctl", "-d"])
        self.pipe = Path(env["CUDA_MPS_PIPE_DIRECTORY"])
        self.assertEqual(self.pipe.parent, self.root)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], GPU)
        self.control.append("start")
        (self.pipe / "control_lock").touch()
        os.mkfifo(str(self.pipe / "control"))
        if self.keep:
            (self.pipe / "unknown").write_text("unchanged")

    def clients(self, cmd, env, input, **kwargs):
        self.assertEqual(input, "ps\n")
        self.assertEqual(str(self.pipe), env["CUDA_MPS_PIPE_DIRECTORY"])
        return "".join("%d 1 999 %s 44 child\n" % (i + 23, GPU[:22]) for i in range(self.nclients))

    def quit(self, cmd, env, input, **kwargs):
        self.assertEqual(str(self.pipe), env["CUDA_MPS_PIPE_DIRECTORY"])
        self.assertEqual(input, b"quit\n")
        self.control.append("quit")
        if self.quit_failure:
            raise sp.CalledProcessError(1, cmd)

    def invoke(self, mode, ranks=4, body="pass"):
        self.counter += 1
        log = self.root / str(self.counter)
        with contextlib.redirect_stderr(io.StringIO()):
            rc = run.main(["--mode", mode, "--ranks", str(ranks), "--log-dir", str(log),
                           "--", sys.executable, "-B", "-c", body])
        return rc, json.loads((log / "status.json").read_text())

    def test_auto_private_subset_and_full(self):
        for n in (4, 8, 16):
            self.nclients = n
            code = "import os; assert os.environ['CUDA_VISIBLE_DEVICES'] == %r" % GPU
            rc, result = self.invoke("auto", n, code)
            self.assertEqual((rc, result["effective"], result["max_clients"]), (0, "private", n))
            self.assertFalse(self.pipe.exists())
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(self.control, ["start", "quit"] * 3)

    def test_trivial_paths(self):
        for mode, n in (("off", 4), ("auto", 1)):
            rc, result = self.invoke(mode, n, "import os; assert 'CUDA_MPS_PIPE_DIRECTORY' not in os.environ")
            self.assertEqual((rc, result["effective"]), (0, "off"))
        self.assertEqual(self.invoke("on", 1)[0], 125)
        self.probe.assert_not_called()

    def test_external_endpoint(self):
        self.endpoint.return_value = True
        self.assertEqual(self.invoke("auto")[1]["effective"], "external")
        for mode in ("off", "on"):
            rc, status = self.invoke(mode)
            self.assertEqual((rc, status["child_exit"]), (125, None))
        self.probe.assert_not_called()

    def test_unsupported(self):
        for k, v in [("SLURM_JOB_GPUS", "0,1"), ("SLURM_NTASKS", "3"), ("CUDA_VISIBLE_DEVICES", "")]:
            with patch.dict(os.environ, {k: v}):
                self.assertEqual(self.invoke("auto")[1]["effective"], "off")
                self.assertEqual(self.invoke("on")[0], 125)
        self.busy = True
        self.assertEqual(self.invoke("on")[0], 125)
        self.busy = False
        self.driver.return_value = "different GPU"
        self.assertEqual(self.invoke("on")[0], 125)
        self.tools.return_value = None
        self.assertEqual(self.invoke("auto")[1]["effective"], "off")
        self.start.assert_not_called()

    def test_no_automatic_relaunch(self):
        self.nclients = 1
        rc, result = self.invoke("auto")
        self.assertEqual((rc, result["child_exit"], result["max_clients"]), (125, 0, 1))
        self.assertEqual(self.control, ["start", "quit"])

    def test_child_failure(self):
        rc, result = self.invoke("on", body="raise SystemExit(42)")
        self.assertEqual((rc, result["child_exit"], result["cleanup"]), (42, 42, "ok"))

    def test_signal(self):
        body = "import os,signal,time; os.kill(os.getppid(),signal.SIGTERM); time.sleep(2)"
        rc, result = self.invoke("on", body=body)
        self.assertEqual((rc, result["cleanup"]), (128 + signal.SIGTERM, "ok"))

    def test_startup_failure(self):
        self.start.side_effect = sp.CalledProcessError(1, ["mock-ctl"])
        rc, result = self.invoke("auto")
        self.assertEqual((rc, result["child_exit"]), (125, None))
        self.assertFalse(self.control)

    def test_quit_failure(self):
        self.quit_failure = True
        rc, result = self.invoke("on")
        self.assertEqual((rc, result["cleanup"]), (125, "failed"))
        self.assertTrue((self.pipe / "control_lock").exists())

    def test_unknown_output_preserved(self):
        self.keep = True
        rc, result = self.invoke("on")
        self.assertEqual((rc, result["cleanup"]), (125, "failed"))
        self.assertEqual((self.pipe / "unknown").read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
