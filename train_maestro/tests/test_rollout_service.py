"""CPU tests for managed rollout lifecycle (no vLLM or GPUs required)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from train_maestro_8b.run import rollout_service as service


class ManagedRolloutTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"distributed": {"server_host": "127.0.0.1", "server_port": 8000}}
        self.cmd = ["vllm", "serve", "/model"]
        self.env = {"CUDA_VISIBLE_DEVICES": "0"}
        compat = patch.object(service, "patch_flashinfer_fd_exchange")
        self.compat = compat.start()
        self.addCleanup(compat.stop)

    def test_start_and_reuse_healthy_owned_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = Mock(pid=123)
            with patch.object(service.subprocess, "Popen", return_value=child) as spawn, \
                 patch.object(service, "process_identity", return_value="42"), \
                 patch.object(service.os, "getpgid", return_value=123), \
                 patch.object(service.os, "getsid", return_value=123), \
                 patch.object(service, "port_open", return_value=False), \
                 patch.object(service, "healthy", return_value=True):
                service.ensure_server(self.cfg, self.cmd, self.env, root, timeout=1)
                service.ensure_server(self.cfg, self.cmd, self.env, root, timeout=1)
                spawn.assert_called_once()
                self.compat.assert_called_once()
                self.assertTrue(spawn.call_args.kwargs["start_new_session"])
                self.assertEqual(service.read_state(root / "service.json")["pid"], 123)
                with self.assertRaisesRegex(RuntimeError, "configuration changed"):
                    service.ensure_server(self.cfg, ["vllm", "serve", "/other"], self.env, root, timeout=1)

    def test_foreign_port_is_not_reused_or_killed(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(service, "port_open", return_value=True), \
             patch.object(service.subprocess, "Popen") as spawn, \
             patch.object(service.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                service.ensure_server(self.cfg, self.cmd, self.env, Path(tmp), timeout=1)
            spawn.assert_not_called()
            self.compat.assert_not_called()
            kill.assert_not_called()

    def test_startup_failure_cleans_owned_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(service.subprocess, "Popen", return_value=Mock(pid=123)), \
                 patch.object(service, "process_identity", return_value="42"), \
                 patch.object(service, "owned", side_effect=lambda state: bool(state)), \
                 patch.object(service, "port_open", return_value=False), \
                 patch.object(service, "wait_ready", side_effect=TimeoutError("timeout")), \
                 patch.object(service, "terminate_owned") as terminate:
                with self.assertRaises(TimeoutError):
                    service.ensure_server(self.cfg, self.cmd, self.env, root, timeout=1)
                terminate.assert_called_once()
                self.assertFalse((root / "service.json").exists())

    def test_stop_refuses_reused_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service.write_state(root / "service.json", {"pid": 123, "start_time": "old"})
            with patch.object(service, "process_identity", return_value="new"), \
                 patch.object(service.os, "killpg") as kill:
                service.stop_server(root)
                kill.assert_not_called()
            self.assertFalse((root / "service.json").exists())


if __name__ == "__main__":
    unittest.main()
