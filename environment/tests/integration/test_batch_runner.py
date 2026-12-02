"""Exercise the production runner without a model service or generated data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

RUNNER = Path(__file__).resolve().parents[2] / "run_batch.sh"


class BatchRunnerTests(unittest.TestCase):
    def test_fresh_root_routing_and_fail_closed_acceptance(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "bin"
            binary.mkdir()
            fake = binary / "python"
            fake.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['TEST_LOG'], 'a') as out:\n"
                "    out.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "if sys.argv[2] == 'environment.maintenance.validate_batch':\n"
                "    print(json.dumps({'status': 'fail'}))\n"
                "    sys.exit(1)\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            log = root / "calls.jsonl"
            batch = root / "pilot with spaces"
            env = {**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                   "TEST_LOG": str(log)}
            cmd = ["bash", str(RUNNER), str(batch), "50", "50", "250"]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 6)
            self.assertEqual([call[:2] for call in calls], [
                ["-m", "environment"], ["-m", "environment"],
                ["-m", "environment"], ["-m", "environment"],
                ["-m", "environment.data_export"],
                ["-m", "environment.maintenance.validate_batch"],
            ])
            self.assertEqual([call[2] for call in calls[:4]],
                             ["construct-tasks", "synthesize-trajectories",
                              "intervene-preserving", "intervene-disrupting"])
            self.assertEqual(calls[0][calls[0].index("--target") + 1], "50")
            self.assertEqual(calls[2][calls[2].index("--target") + 1], "50")
            self.assertEqual(calls[2][calls[2].index("--canonical-dir") + 1], str(batch / "canonical"))
            self.assertEqual(calls[2][calls[2].index("--output-dir") + 1], str(batch / "goal_preserving"))
            self.assertEqual(calls[3][calls[3].index("--canonical-dir") + 1], str(batch / "canonical"))
            self.assertNotIn(str(batch / "goal_preserving"), calls[3])
            self.assertEqual(calls[3][calls[3].index("--target") + 1], "250")
            self.assertEqual(calls[2][3::2] + ["--contrast-reference"], calls[3][3::2])
            self.assertEqual(calls[3][calls[3].index("--contrast-reference") + 1],
                             str(batch / "goal_preserving/private/contrast_catalog.json"))
            self.assertEqual(calls[4][calls[4].index("--batch-dir") + 1], str(batch))
            self.assertEqual(json.loads((batch / "acceptance.json").read_text()),
                             {"status": "fail"})
            previous = log.read_text()
            retry = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(retry.returncode, 2)
            self.assertEqual(log.read_text(), previous)
            invalid = subprocess.run(["bash", str(RUNNER), str(root / "invalid"), "0", "50", "250"],
                                     env=env, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
