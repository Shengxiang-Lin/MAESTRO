"""Isolated launcher for the official AsyncGRPO vLLM/PEFT profile."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from train_maestro.policy import async_backend as backend


def gpu_ids(value):
    ids = value.split(",")
    if not ids or any(not x.isdecimal() for x in ids) or len(set(map(int, ids))) != len(ids):
        raise argparse.ArgumentTypeError("Use unique comma-separated physical GPU indices")
    return tuple(int(x) for x in ids)


def validate_topology(rollout, training):
    if not rollout or not training or set(rollout) & set(training):
        raise ValueError("Rollout and training GPU sets must be disjoint")


def assert_idle_gpus(ids):
    """Fail closed rather than compete with another active CUDA job."""
    def query(option, fields):
        output = subprocess.check_output(
            ["nvidia-smi", option + "=" + fields, "--format=csv,noheader,nounits"],
            text=True,
        )
        return [tuple(x.strip() for x in line.split(",")) for line in output.splitlines() if line.strip()]

    index_to_uuid = {int(i): uuid for i, uuid in query("--query-gpu", "index,uuid")}
    if not set(ids) <= set(index_to_uuid):
        raise ValueError("Requested physical GPU index is not visible to nvidia-smi")
    selected = {index_to_uuid[i] for i in ids}
    busy = [(uuid, pid) for uuid, pid in query("--query-compute-apps", "gpu_uuid,pid") if uuid in selected]
    if busy:
        raise RuntimeError(f"Requested GPUs already have compute processes: {busy}; stop the existing job or use idle GPUs")


def server_command(cfg, args, rollout):
    m, r = cfg["model"], cfg["rollout"]
    # Runtime adapter updates require a single API server in vLLM 0.27.1 and 0.32.0.
    return [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(cfg["paths"]["model"]),
        "--host", "127.0.0.1", "--port", str(args.server_port), "--dtype", "bfloat16",
        "--tensor-parallel-size", str(len(rollout)), "--max-model-len", str(m["max_seq_length"]),
        "--gpu-memory-utilization", str(r["gpu_memory_utilization"]),
        "--max-num-seqs", str(max(r["max_num_seqs"], args.max_concurrent_rollouts)),
        "--weight-transfer-config", '{"backend":"nccl"}', "--logprobs-mode", "processed_logprobs",
        "--api-server-count", "1", "--enable-lora", "--max-lora-rank", str(m["lora_rank"]),
        "--max-loras", str(args.max_staleness + 2),
    ] + (["--enforce-eager"] if r["enforce_eager"] else [])


def stop(proc):
    if proc is None:
        return
    # Own only this process group; do not touch the existing synchronous service.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def wait_ready(proc, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Async vLLM exited; inspect vllm.log")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError("Async vLLM startup timeout; inspect vllm.log")


def default_output_dir(command, concurrency):
    root = Path(os.environ.get("RUN_ROOT") or "workspace/maestro")
    stem = str(root / "checkpoints/stage2-global-v8-async-")
    return stem + (f"c{concurrency}" if command == "grpo" else "pilot")


def main(argv=None):
    p = backend.parser()
    # Launcher supplies an independent output path when none is specified.
    next(a for a in p._actions if a.dest == "output_dir").required = False
    p.add_argument("command", choices=("check", "pilot", "grpo"))
    p.add_argument("--rollout-gpus", type=gpu_ids, default=(0,))
    p.add_argument("--train-gpus", type=gpu_ids, default=(1,))
    p.add_argument("--startup-timeout", type=int, default=900)
    args = p.parse_args(argv)
    validate_topology(args.rollout_gpus, args.train_gpus)
    if args.command == "pilot":
        if args.max_steps == -1:
            args.max_steps = 5
        if not args.max_train_rows:
            args.max_train_rows = 32
    if not args.output_dir:
        args.output_dir = default_output_dir(args.command, args.max_concurrent_rollouts)
    cfg = backend.config(args)
    dest = cfg["paths"]["output_dir"]
    train_args = []
    for key in ("config", "output_dir", "model", "train_file", "server_port", "max_steps", "max_train_rows",
                "epochs", "lr", "grad_accum", "max_staleness", "max_concurrent_rollouts"):
        val = getattr(args, key)
        if val is not None:
            train_args += ["--" + key.replace("_", "-"), str(val)]
    base = [sys.executable, "-m", "train_maestro.policy.async_backend"]
    # Preflight without reserving a GPU or starting an HTTP service.
    result = subprocess.run(base + train_args + ["--check"],
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if result.returncode:
        raise SystemExit(result.returncode)
    if args.command == "check":
        return
    assert_idle_gpus(args.rollout_gpus + args.train_gpus)
    if args.startup_timeout <= 0:
        raise ValueError("Invalid startup timeout")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", args.server_port))
        except OSError as exc:
            raise RuntimeError("Async port occupied; use a different --server-port") from exc
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Async output directory is not empty; choose a fresh --output-dir")
    dest.mkdir(parents=True, exist_ok=True)
    # Exclusive marker prevents two launches writing the same outputs.
    with (dest / "launch.json").open("x", encoding="utf-8") as f:
        json.dump({"rollout_gpus": args.rollout_gpus, "train_gpus": args.train_gpus,
                   "server": server_command(cfg, args, args.rollout_gpus)}, f, indent=2)
    train_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, args.train_gpus))}
    serve_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, args.rollout_gpus)),
                 "VLLM_SERVER_DEV_MODE": "1", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"}
    server = train = None
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with (dest / "vllm.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(server_command(cfg, args, args.rollout_gpus), env=serve_env,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            wait_ready(server, args.server_port, args.startup_timeout)
            if len(args.train_gpus) == 1:
                command = base
            else:
                # Replicated LoRA data parallel; no claim of sharded memory savings.
                command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                           "--nproc_per_node", str(len(args.train_gpus)), "-m",
                           "train_maestro.policy.async_backend"]
            train = subprocess.Popen(command + train_args, env=train_env, start_new_session=True)
            while train.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError("Async vLLM exited during training")
                time.sleep(2)
            if train.returncode:
                raise RuntimeError(f"Async training exited with status {train.returncode}")
    finally:
        stop(train)
        stop(server)


if __name__ == "__main__":
    main()
