"""CPU regression for the exact FlashInfer import failure, without FlashInfer."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from train_maestro_8b.run import flashinfer_compat as compat
from train_maestro_8b.run import launch_grpo


SOURCE = b"""import array
def _fd_ancillary(fd: int) -> tuple[tuple[int, int, array.array[int]]]:
    return ((1, 2, array.array("i", [fd])),)
"""


class FlashinferCompatibilityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / "comm" / "fd_exchange.py"
        self.path.parent.mkdir()
        spec = patch.object(compat, "find_spec",
                            return_value=SimpleNamespace(submodule_search_locations=[str(root)]))
        self.spec = spec.start()
        self.addCleanup(spec.stop)
        supported = patch.object(compat, "array_annotation_supported", return_value=False)
        self.supported = supported.start()
        self.addCleanup(supported.stop)

    def test_patch_is_targeted_idempotent_and_preserves_execution(self):
        self.path.write_bytes(SOURCE)
        self.path.chmod(0o640)
        self.assertEqual(compat.patch_flashinfer_fd_exchange(), self.path)
        fixed = self.path.read_bytes()
        self.assertEqual(fixed, SOURCE.replace(compat._BAD, compat._FIXED))
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)
        self.assertEqual(self.path.with_suffix(".py.bak").read_bytes(), SOURCE)
        namespace = {}
        exec(compile(fixed, str(self.path), "exec", dont_inherit=True), namespace)
        self.assertEqual(namespace["_fd_ancillary"](7)[0][2].tolist(), [7])
        self.assertIsNone(compat.patch_flashinfer_fd_exchange())
        self.assertEqual(self.path.read_bytes(), fixed)
        self.assertEqual(self.path.with_suffix(".py.bak").read_bytes(), SOURCE)

    def test_no_edit_when_missing_or_upstream_fixed(self):
        self.assertIsNone(compat.patch_flashinfer_fd_exchange())
        fixed = SOURCE.replace(compat._BAD, compat._FIXED)
        self.path.write_bytes(fixed)
        self.assertIsNone(compat.patch_flashinfer_fd_exchange())
        self.assertEqual(self.path.read_bytes(), fixed)
        self.assertFalse(self.path.with_suffix(".py.bak").exists())

    def test_no_edit_when_annotations_postponed_or_runtime_supports_generic(self):
        future = b"from __future__ import annotations\n" + SOURCE
        self.path.write_bytes(future)
        self.assertIsNone(compat.patch_flashinfer_fd_exchange())
        self.assertEqual(self.path.read_bytes(), future)
        self.path.write_bytes(SOURCE)
        self.supported.return_value = True
        self.assertIsNone(compat.patch_flashinfer_fd_exchange())
        self.assertEqual(self.path.read_bytes(), SOURCE)
        self.assertFalse(self.path.with_suffix(".py.bak").exists())

    def test_foreground_serve_applies_patch_but_dry_run_does_not(self):
        with patch.object(compat, "patch_flashinfer_fd_exchange") as repair, \
             patch.object(launch_grpo.os, "execvpe") as execute:
            launch_grpo.main(["--role", "serve", "--dry-run"])
            repair.assert_not_called()
            execute.assert_not_called()
            launch_grpo.main(["--role", "serve"])
            repair.assert_called_once()
            execute.assert_called_once()


if __name__ == "__main__":
    unittest.main()
