"""Linux-only lifecycle for the pipeline's dedicated vLLM server.

Persist only the process identity and launch configuration, never API keys.
An unrelated process occupying the port is not reused or stopped.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import urlopen

from train_maestro_8b.run.flashinfer_compat import patch_flashinfer_fd_exchange


@contextmanager
def locked(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def process_identity(pid: int) -> str | None:
    """Linux /proc start time distinguishes a live process from PID reuse."""
    if type(pid) is not int or pid <= 1:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):
            return None
        return fields[19]
    except (OSError, IndexError):
        return None


def owned(state: dict) -> bool:
    pid = state.get("pid")
    start = state.get("start_time")
    if not isinstance(start, str) or not start or process_identity(pid) != start:
        return False
    try:
        return os.getpgid(pid) == pid and os.getsid(pid) == pid
    except OSError:
        return False


def read_state(path: Path) -> dict:
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise RuntimeError("Invalid rollout service state: " + str(path))
    return state


def write_state(path: Path, state: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def healthy(host: str, port: int) -> bool:
    try:
        with urlopen(f"http://{host}:{port}/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def terminate_owned(state: dict, timeout: float = 15):
    if not owned(state):
        return
    pid = state["pid"]
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout
    while owned(state) and time.monotonic() < deadline:
        time.sleep(0.2)
    if owned(state):
        os.killpg(pid, signal.SIGKILL)


def wait_ready(state: dict, host: str, port: int, deadline: float, log: Path):
    while time.monotonic() < deadline:
        if not owned(state):
            raise RuntimeError(f"vLLM exited before becoming healthy; inspect {log}")
        if healthy(host, port):
            if not owned(state):
                raise RuntimeError(f"vLLM exited during health check; inspect {log}")
            print(f"[MAESTRO] vLLM ready at {host}:{port}; log={log}", flush=True)
            return
        time.sleep(2)
    raise TimeoutError(f"vLLM startup timed out; inspect {log}")


def ensure_server(cfg: dict, cmd: list[str], env: dict, directory: Path, *, timeout: float):
    if not timeout > 0:
        raise ValueError("vLLM startup timeout must be positive")
    directory = Path(directory).expanduser().resolve()
    dist = cfg["distributed"]
    host, port = dist["server_host"], dist["server_port"]
    signature = {"command": cmd, "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"]}
    path = directory / "service.json"
    log = directory / "vllm.log"
    with locked(directory):
        state = read_state(path)
        if owned(state):
            if state.get("signature") != signature:
                raise RuntimeError("Managed vLLM configuration changed; run pipeline.sh stop-vllm first")
            wait_ready(state, host, port, time.monotonic() + timeout, log)
            return
        if port_open(host, port):
            raise RuntimeError(
                f"Port {host}:{port} already occupied by an unmanaged service. "
                "Stop it manually or explicitly set GRPO_AUTO_SERVE=0 for an existing vLLM."
            )
        path.unlink(missing_ok=True)
        patch_flashinfer_fd_exchange()
        with log.open("ab") as output:
            child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL,
                                     stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        state = {"pid": child.pid, "start_time": process_identity(child.pid),
                 "signature": signature}
        try:
            if not owned(state):
                raise RuntimeError(f"vLLM exited at launch; inspect {log}")
            write_state(path, state)
            print(f"[MAESTRO] Starting vLLM PID {child.pid}; log={log}", flush=True)
            wait_ready(state, host, port, time.monotonic() + timeout, log)
        except BaseException:
            terminate_owned(state)
            path.unlink(missing_ok=True)
            raise


def stop_server(directory: Path):
    directory = Path(directory).expanduser().resolve()
    with locked(directory):
        path = directory / "service.json"
        state = read_state(path)
        if owned(state):
            terminate_owned(state)
            print("[MAESTRO] Stopped managed vLLM", flush=True)
        else:
            print("[MAESTRO] No running managed vLLM", flush=True)
        path.unlink(missing_ok=True)
