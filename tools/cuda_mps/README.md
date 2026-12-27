# Single-GPU CUDA MPS launcher

Run this once from the allocated batch shell around a foreground MPI command. Use a fresh output directory for every arm and a parent directory that already exists. The wrapper inherits the caller's environment, command streams, working directory and Slurm allocation. It does not edit an activation profile, GPU mode, or system service.

~~~bash
n=4
python3 -B run_mps.py --mode auto --ranks "$n" --log-dir "$PWD/mps-run" -- \
    mpirun -np "$n" --bind-to core --map-by slot "$LMP" -partition "${n}x1" \
    -k on g 1 -sf kk -pk kokkos gpu/aware off -in in.run
~~~

Use a matching input and GPU allocation. The calling job is responsible for the executable, model, one-rank-per-bead layout, compatible site policy, CPU binding, safety stops and memory headroom. Do not put the wrapper inside each MPI rank or surround a launcher that submits a second job.

## Modes

| Mode | Behavior |
|---|---|
| off (default) | Keep the command unchanged. Reject a pre-existing default pipe or MPS environment because a plain baseline cannot be guaranteed. |
| auto | Attempt private MPS for two or more concurrent GPU ranks only after preflight. When preflight cannot establish capability, pass through the command unchanged. An inherited endpoint or environment is labeled external and is never controlled by the launcher. |
| on | Require a verified private service. Reject unsupported layouts, single ranks, busy devices, inherited MPS configuration, foreign daemons, or unavailable tools. |

The private path supports Linux, Python 3.6+ and a single running Slurm job on one node with one GPU. The allocation needs at least as many tasks as ranks. It checks the job owner, global GPU ID in detailed Slurm GRES, exactly one CUDA and NVML device with matching UUID, and no active compute clients. The NVML and CUDA indices may differ from Slurm's GPU index. The full UUID is used for daemon and clients. Multiple GPUs, distributed management, MIG, and scheduler-managed MPS optimization require separate site validation. Auto expresses eligibility, not guaranteed speedup.

Private mode uses a fresh 0700 pipe directory under /tmp, isolated server logs and a child-only environment. The launcher samples concurrent client PIDs using the private control endpoint until it observes the requested number. A very short command may finish before the samples verify active clients. Use independent server logs, measured application activity and matched numerical tests to validate a deployment. Avoid foreign clients in the same allocation.

After startup is attempted, neither on nor auto ever retries a command. A failed run may already have written partial outputs. Check them before deciding how to resume. The foreground process must wait for all of its clients to exit. HUP, INT and TERM are forwarded to the child process group. The wrapper uses synchronous quit for its own daemon after the child returns. It only removes its own session's sockets, FIFOs and empty control lock after successful shutdown. An unexpected file, changed pipe identity, or failed quit requires inspection. SIGKILL and node failure cannot be trapped.

## Evidence

- status.json records requested mode, effective path (off, external, private or refused), reason, number of ranks, private device UUID, monitored PIDs, peak client count, child exit status, cleanup outcome and any error. External means unmanaged settings were found. It does not certify that clients joined a service.
- clients.txt stores the largest observed private client snapshot. mpslogs records daemon diagnostics. These may include local process paths. Keep them in the private job records.
- Exit code zero requires a successful child and successful wrapper checks. A nonzero child exit is preserved. Signals map to 128 plus their number. A wrapper error after a successful child, or a rejected preflight, returns 125. Read status.json for simultaneous failures.

Run the isolated tests in this directory using Python's standard library. The tests mock the scheduler, GPU and daemon commands and launch only short CPU-only child processes.

~~~bash
python3 -B -m unittest -v test_run_mps
~~~
