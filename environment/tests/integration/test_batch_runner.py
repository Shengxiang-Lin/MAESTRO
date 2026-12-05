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
                "    from pathlib import Path\n"
                "    Path(sys.argv[sys.argv.index('--output') + 1]).write_text(json.dumps({'status': 'fail'}))\n"
                "    print('[MAESTRO | Batch Acceptance] FAIL')\n"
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
            self.assertEqual(calls[0][:2], ["-m", "environment.maintenance.preflight"])
            calls = calls[1:]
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
            self.assertEqual(calls[2][3::2], calls[3][3::2])
            self.assertNotIn("--contrast-reference", calls[3])
            self.assertEqual(calls[4][calls[4].index("--batch-dir") + 1], str(batch))
            self.assertIn("--summary", calls[4])
            self.assertEqual(calls[5][calls[5].index("--output") + 1], str(batch / "acceptance.json"))
            self.assertIn("MAESTRO | Batch Acceptance", result.stdout)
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


    def test_capacity_only_routes_both_partitions_without_publication(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "bin"
            binary.mkdir()
            fake = binary / "python"
            fake.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['TEST_LOG'], 'a') as out:\n"
                "    out.write(json.dumps(sys.argv[1:]) + '\\n')\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            log = root / "calls.jsonl"
            batch = root / "capacity with spaces"
            env = {**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                   "TEST_LOG": str(log)}
            cmd = ["bash", str(RUNNER), str(batch), "50", "250", "250",
                   "--capacity-only"]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(calls[0][:2], ["-m", "environment.maintenance.preflight"])
            self.assertIn("--capacity-only", calls[0])
            calls = calls[1:]
            self.assertEqual([call[2] for call in calls], [
                "construct-tasks", "synthesize-trajectories", "audit-evidence-opportunities",
                "intervene-preserving", "intervene-disrupting"])
            self.assertNotIn("--public-goal-resolution", calls[1])
            for call, name in zip(calls[3:], ("capacity_preserving", "capacity_disrupting")):
                self.assertIn("--capacity-only", call)
                self.assertEqual(call[call.index("--canonical-dir") + 1], str(batch / "canonical"))
                self.assertEqual(call[call.index("--output-dir") + 1], str(batch / name))
            self.assertEqual(calls[3][3::2], calls[4][3::2])
            self.assertNotIn("--contrast-reference", calls[4])
            self.assertEqual(calls[2][calls[2].index("--episodes") + 1],
                             str(batch / "canonical/main/episodes.jsonl"))
            self.assertFalse((batch / "acceptance.json").exists())
            self.assertFalse((batch / "unified").exists())
            self.assertIn("Capacity diagnostics only", result.stdout)
            previous = log.read_text()
            invalid = subprocess.run(["bash", str(RUNNER), str(root / "bad"), "50", "250", "250",
                                      "--unknown"], env=env, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse((root / "bad").exists())
            self.assertEqual(log.read_text(), previous)

    def test_parallel_interventions_wait_for_both_banks_and_fail_closed(self):
        # Mock only the CLI processes, not the shell runner. Each worker
        # waits for the other to start, so a serial implementation fails.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "bin"
            binary.mkdir()
            fake = binary / "python"
            fake.write_text(
                f"#!{sys.executable}\n"
                + """import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
root = Path(os.environ["TEST_BATCH"])
with open(os.environ["TEST_LOG"], "a") as out:
    out.write(json.dumps(args) + "\\n")
if args[1] == "environment" and args[2].startswith("intervene-"):
    out = Path(args[args.index("--output-dir") + 1])
    out.mkdir(parents=True)
    assert "--capacity-only" not in args
    assert "--contrast-reference" not in args
    assert Path(args[args.index("--canonical-dir") + 1]) == root / "canonical"
    partition = args[2].removeprefix("intervene-")
    peer = "disrupting" if partition == "preserving" else "preserving"
    (root / (partition + ".started")).touch()
    deadline = time.monotonic() + 5
    while not (root / (peer + ".started")).exists():
        if time.monotonic() > deadline:
            sys.exit(9)
        time.sleep(0.01)
    (root / (partition + ".finished")).touch()
    print(partition + " review finished")
    if partition == os.environ.get("TEST_FAILED_BANK"):
        sys.exit(7)
elif args[1] == "environment.data_export":
    assert (root / "preserving.finished").exists()
    assert (root / "disrupting.finished").exists()
elif args[1] == "environment.maintenance.validate_batch":
    Path(args[args.index("--output") + 1]).write_text(json.dumps({"status": "pass"}))
    print("[MAESTRO | Batch Acceptance] PASS")
""",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            for case, options in (
                ("success", {}),
                ("preserving_failure", {"TEST_FAILED_BANK": "preserving"}),
                ("disrupting_failure", {"TEST_FAILED_BANK": "disrupting"}),
            ):
                with self.subTest(case=case):
                    batch = root / ("parallel " + case)
                    log = root / (case + ".jsonl")
                    env = {**os.environ, **options,
                           "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                           "TEST_LOG": str(log), "TEST_BATCH": str(batch)}
                    result = subprocess.run(
                        ["bash", str(RUNNER), str(batch), "50", "250", "250",
                         "--parallel-interventions"], env=env, capture_output=True,
                        text=True, timeout=20)
                    calls = [json.loads(line) for line in log.read_text().splitlines()]
                    self.assertEqual(calls[0][:2], ["-m", "environment.maintenance.preflight"])
                    calls = calls[1:]
                    banks = {call[2]: call for call in calls
                             if call[1] == "environment" and call[2].startswith("intervene-")}
                    self.assertEqual(set(banks), {"intervene-preserving", "intervene-disrupting"})
                    for call in banks.values():
                        self.assertNotIn("--capacity-only", call)
                        self.assertNotIn("--contrast-reference", call)
                    self.assertEqual(banks["intervene-preserving"][3::2],
                                     banks["intervene-disrupting"][3::2])
                    if case == "success":
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(json.loads((batch / "acceptance.json").read_text()),
                                         {"status": "pass"})
                        self.assertEqual(len(calls), 6)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse((batch / "acceptance.json").exists())
                        self.assertNotIn("environment.data_export", [c[1] for c in calls])
                    for partition in ("preserving", "disrupting"):
                        self.assertTrue((batch / (partition + ".finished")).exists())
                        self.assertIn(partition + " review finished",
                                      (batch / "logs" / ("goal_" + partition + ".log")).read_text())

    def test_preflight_failure_does_not_create_batch_or_start_generation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "python"
            fake.write_text("#!/bin/sh\n[ \"$2\" = environment.maintenance.preflight ] || exit 99\nexit 7\n")
            fake.chmod(0o755)
            batch = root / "uncreated" / "batch"
            result = subprocess.run(
                ["bash", str(RUNNER), str(batch), "50", "250", "250"],
                env={**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 7)
            self.assertFalse(batch.parent.exists())

    def test_parallel_and_capacity_only_cannot_be_combined(self):
        with TemporaryDirectory() as tmp:
            batch = Path(tmp) / "invalid"
            result = subprocess.run(
                ["bash", str(RUNNER), str(batch), "50", "250", "250",
                 "--parallel-interventions", "--capacity-only"],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(batch.exists())


if __name__ == "__main__":
    unittest.main()
