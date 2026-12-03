"""Shell-level regression: optional empty Stage2 args cannot skip Python."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "train_maestro/run/pipeline.sh"


class PipelineShellRoutingTests(unittest.TestCase):
    def test_phase_pilot_50_config(self):
        from train_maestro.evidence.config import DEFAULT_CONFIG, load_config, profile_values
        cfg = load_config(DEFAULT_CONFIG.with_name("phase_pilot_50.yaml"))
        _, values = profile_values(cfg, "qwen3-8b")
        _, smoke = profile_values(cfg, "qwen3-8b", smoke=True)
        self.assertEqual(values["DA_UNIFIED_DIR"], ROOT / "environment/data/pilots/phase_pilot_50/unified")
        self.assertEqual(values["EVIDENCE_DATA"], ROOT / "workspace/maestro/phase_pilot_50/stage1_sft")
        self.assertEqual(values["EVIDENCE_EPOCHS"], 3)
        self.assertEqual(values["EVIDENCE_SKIP_OVERLONG"], 1)
        self.assertEqual(values["EVIDENCE_TRAIN_FRACTION"], 0.5)
        self.assertEqual(values["EVIDENCE_SAMPLING_SEED"], 17)
        self.assertEqual(values["GRPO_TRAIN_FRACTION"], 0.5)
        self.assertEqual(values["GRPO_SAMPLING_SEED"], 29)
        self.assertEqual(values["EVIDENCE_CKPT"].name, "sft-epoch3")
        self.assertEqual(smoke["EVIDENCE_MAX_STEPS"], 20)
        self.assertNotEqual(smoke["EVIDENCE_CKPT"], values["EVIDENCE_CKPT"])

    def test_named_profiles_and_custom_config(self):
        import yaml
        from train_maestro.evidence.config import DEFAULT_CONFIG, load_config, profile_values
        cfg = load_config()
        _, a = profile_values(cfg, "qwen3-8b")
        _, b = profile_values(cfg, "qwen3.5-9b")
        self.assertEqual(a["EVIDENCE_DATA"], b["EVIDENCE_DATA"])
        self.assertNotEqual(a["EVIDENCE_CKPT"], b["EVIDENCE_CKPT"])
        self.assertEqual(a["EVIDENCE_EPOCHS"], 1)
        self.assertEqual(a["EVIDENCE_SKIP_OVERLONG"], 0)
        self.assertEqual(a["EVIDENCE_REASONING_WEIGHT"], 1.0)
        self.assertEqual(a["EVIDENCE_ACTION_WEIGHT"], 1.0)
        self.assertIn("final_500_10000", str(a["EVIDENCE_DATA"]))
        self.assertEqual(a["DA_UNIFIED_DIR"], ROOT / "environment/data/batches/final_500_10000/unified")
        self.assertEqual(a["DA_DATA"], ROOT / "workspace/maestro/final_500_10000/stage2_grpo")
        self.assertEqual(a["GRPO_LORA_RANK"], 32)
        self.assertEqual(a["EVIDENCE_SAVE_STEPS"], 100)
        self.assertEqual(a["EVIDENCE_UNSLOTH_BLOCK_COMPILE"], "")
        self.assertEqual(b["EVIDENCE_UNSLOTH_BLOCK_COMPILE"], "0")
        _, smoke = profile_values(cfg, "qwen3.5-9b", smoke=True)
        self.assertNotEqual(smoke["EVIDENCE_CKPT"], b["EVIDENCE_CKPT"])
        self.assertEqual(smoke["EVIDENCE_MAX_STEPS"], 20)
        self.assertEqual(smoke["EVIDENCE_UNSLOTH_BLOCK_COMPILE"], "0")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            profile_values(cfg, "unknown")
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg["paths"]["experiment_root"] = str(base/"experiment")
            cfg["paths"]["unified_dir"] = str(base/"source")
            cfg["paths"]["split_map"] = str(base/"split.json")
            for name in cfg["profiles"]:
                model = base/name
                model.mkdir()
                cfg["profiles"][name]["model"] = str(model)
            cfg["training"]["lr"] = 0.00002
            cfg["training"]["skip_overlong"] = True
            config = base/"custom.yaml"
            config.write_text(yaml.safe_dump(cfg))
            data = base/"experiment"/"stage1_sft"
            data.mkdir(parents=True)
            for name in ("train.jsonl","val.jsonl","splits.json","summary.json"):
                (data/name).write_text("mock")
            (base/"bin").mkdir()
            fake = base/"bin"/"python"
            fake.write_text('#!/usr/bin/env bash\n'
                'if [[ "$*" == "-m train_maestro.policy.config_options "* || "$*" == "-m train_maestro.evidence.config "* ]]; then exec "$TEST_REAL_PYTHON" "$@"; fi\n'
                'printf "CMD %s\\n" "$*"\n'
                'printf "ENV %s %s\\n" "$PYTHONUNBUFFERED" "$PYTORCH_ALLOC_CONF"\n'
                'printf "BLOCK_COMPILE=%s\\n" "${UNSLOTH_BLOCK_COMPILE-unset}"\n')
            fake.chmod(0o755)
            env = {**os.environ,"TEST_REAL_PYTHON":sys.executable,
                   "PATH":str(base/"bin")+os.pathsep+os.environ["PATH"],
                   "EVIDENCE_CONFIG":str(config),"MODEL":"/stale/model",
                   "RUN_ROOT":"/stale/run","EVIDENCE_DATA":"/stale/data",
                   "EVIDENCE_CKPT":"/stale/checkpoint","EVIDENCE_EPOCHS":"9",
                   "GRPO_LORA_RANK":"8","EVIDENCE_RESUME_FROM":"stale"}
            env.pop("UNSLOTH_BLOCK_COMPILE", None)
            env.pop("EVIDENCE_UNSLOTH_BLOCK_COMPILE", None)
            def call(command, *extra):
                return subprocess.run(["bash",str(PIPELINE),command,"qwen3.5-9b",*extra],
                    cwd=ROOT,env=env,text=True,capture_output=True,timeout=20)
            # Dataset construction uses only YAML paths, independent of models.
            cfg["profiles"]["qwen3.5-9b"]["grpo_config"] = "/missing/grpo.yaml"
            config.write_text(yaml.safe_dump(cfg))
            result = subprocess.run(["bash", str(PIPELINE), "stage1-data"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn(f"--source-dir {base/'source'}",result.stdout)
            self.assertIn(f"--output-dir {data}",result.stdout)
            self.assertIn(f"--split-map {base/'split.json'}",result.stdout)
            self.assertNotIn("/stale/",result.stdout)
            self.assertNotIn("--model",result.stdout)
            self.assertNotIn("policy.config_options",result.stdout)
            self.assertIn("-m train_maestro.evidence.data",result.stdout)
            self.assertIn(f"--train-fraction {cfg['data']['sft_train_fraction']}",result.stdout)
            self.assertIn(f"--sampling-seed {cfg['data']['sft_sampling_seed']}",result.stdout)
            result = subprocess.run(["bash", str(PIPELINE), "stage2-data"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn("-m train_maestro.data.prepare_grpo", result.stdout)
            self.assertIn(f"--train-fraction {cfg['data']['grpo_train_fraction']}",result.stdout)
            self.assertIn(f"--sampling-seed {cfg['data']['grpo_sampling_seed']}",result.stdout)
            self.assertIn(f"--output-dir {base/'experiment'/'stage2_grpo'}", result.stdout)
            self.assertNotIn("train_maestro.evidence.data", result.stdout)
            # Combined data-only command reuses the exact SFT Scene split
            # even when the configuration supplies a different split path.
            grpo_split = base / "experiment" / "stage2_grpo" / "splits.json"
            grpo_split.parent.mkdir(parents=True, exist_ok=True)
            grpo_split.write_bytes((data / "splits.json").read_bytes())
            result = subprocess.run(["bash", str(PIPELINE), "prepare-data"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            calls = [line for line in result.stdout.splitlines() if line.startswith("CMD ")]
            self.assertEqual(len(calls), 2, result.stdout)
            self.assertIn("train_maestro.evidence.data", calls[0])
            self.assertIn(f"--split-map {base/'split.json'}", calls[0])
            self.assertIn("train_maestro.data.prepare_grpo", calls[1])
            self.assertIn(f"--split-map {data/'splits.json'}", calls[1])
            self.assertNotIn("--model", result.stdout)
            grpo_split.write_text("different split")
            result = subprocess.run(["bash", str(PIPELINE), "prepare-data"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Scene split files differ", result.stderr)
            bad = call("stage1-data")
            self.assertNotEqual(bad.returncode,0)
            cfg["profiles"]["qwen3.5-9b"]["grpo_config"] = "train_maestro/policy/grpo_config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            for command in ("evidence-check","evidence-train","evidence-smoke","evidence-resume"):
                result = call(command)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertNotIn("/stale/",result.stdout)
                self.assertIn(f"--model {base/'qwen3.5-9b'}",result.stdout)
                self.assertIn("--epochs 1",result.stdout)
                self.assertIn("--skip_overlong",result.stdout)
                self.assertIn("--lr 2e-05",result.stdout)
                self.assertIn("--lora_rank 32",result.stdout)
                self.assertIn("ENV 1 expandable_segments:True",result.stdout)
                self.assertIn("\nBLOCK_COMPILE=0\n", result.stdout)
                self.assertIn("sft-smoke20" if command=="evidence-smoke" else "sft-epoch1",result.stdout)
                self.assertEqual("--resume_from_checkpoint latest" in result.stdout,command=="evidence-resume")
            # The Qwen3-8B profile must not inherit the Qwen3.5 workaround.
            result = subprocess.run(["bash", str(PIPELINE), "evidence-train", "qwen3-8b"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("\nBLOCK_COMPILE=unset\n", result.stdout)
            # GRPO uses a separate dataset, not Stage1 JSONL.
            grpo_data = base / "experiment" / "stage2_grpo"
            for name in ("train.parquet", "summary.json", "splits.json",
                         "private/decision_reward_states.jsonl", "private/scenes.jsonl",
                         "private/claim_state_supervision.jsonl"):
                path = grpo_data / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("mock")
            result = call("preflight")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(f"--train_file {base/'experiment'/'stage2_grpo'/'train.parquet'}", result.stdout)
            self.assertIn(f"--decision_states {base/'experiment'/'stage2_grpo'/'private/decision_reward_states.jsonl'}",result.stdout)
            self.assertNotIn("prepare_grpo",result.stdout)
            self.assertIn("\nBLOCK_COMPILE=unset\n", result.stdout)
            self.assertNotIn("\nBLOCK_COMPILE=0\n", result.stdout)
            result = call("async-check")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("-m train_maestro.run.async_launch check",result.stdout)
            self.assertIn("\nBLOCK_COMPILE=unset\n", result.stdout)
            result = call("evidence-train","--background")
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn("PID:",result.stdout)
            log = Path(result.stdout.split("LOG: ",1)[1].strip())
            self.assertEqual(log.parent,base/"experiment"/"qwen3.5-9b"/"logs")
            # The child is a stub in this test; wait briefly for its stdout.
            import time
            for _ in range(100):
                if "CMD " in log.read_text():
                    break
                time.sleep(.02)
            self.assertIn("--epochs 1",log.read_text())
            self.assertIn("\nBLOCK_COMPILE=0\n", log.read_text())

    def test_stage1_save_controls_reach_trainer(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/"model").mkdir()
            (base/"data").mkdir()
            for name in ("train.jsonl", "val.jsonl", "splits.json", "summary.json"):
                (base/"data"/name).write_text("mock")
            (base/"bin").mkdir()
            fake=base/"bin"/"python"
            fake.write_text('#!/usr/bin/env bash\n'
                'if [[ "$*" == "-m train_maestro.policy.config_options "* || "$*" == "-m train_maestro.evidence.config "* ]]; then exec "$TEST_REAL_PYTHON" "$@"; fi\n'
                'printf "%s\\n" "$*"\n')
            fake.chmod(0o755)
            env={**os.environ,"MODEL":str(base/"model"),"RUN_ROOT":str(base/"run"),
                 "EVIDENCE_DATA":str(base/"data"),"EVIDENCE_SAVE_STEPS":"50",
                 "EVIDENCE_SAVE_TOTAL_LIMIT":"2","EVIDENCE_RESUME_FROM":"latest",
                 "TEST_REAL_PYTHON":sys.executable,"PATH":str(base/"bin")+os.pathsep+os.environ["PATH"]}
            for command in ("evidence-train","evidence-check"):
                result=subprocess.run(["bash",str(PIPELINE),command],cwd=ROOT,env=env,
                                      text=True,capture_output=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn("--save_steps 50 --save_total_limit 2",result.stdout)
                if command=="evidence-train":
                    self.assertIn("--resume_from_checkpoint latest",result.stdout)
                else:
                    self.assertNotIn("--resume_from_checkpoint",result.stdout)

    def test_default_unset_optional_arguments_reach_python(self):
        """Under set -e, preflight/judge/pilot/grpo must never silently exit."""
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "model").mkdir()
            (base / "data").mkdir()
            (base / "data/train.parquet").write_bytes(b"mock")
            bin_dir = base / "bin"
            bin_dir.mkdir()
            fake = bin_dir / "python"
            fake.write_text(
                '#!/usr/bin/env bash\n'
                'set -e\n'
                'if [[ "$1" == "-" || "$*" == "-m train_maestro.policy.config_options "* ]]; then exec "$TEST_REAL_PYTHON" "$@"; fi\n'
                'printf "FAKE_PYTHON %s\\n" "$*"\n'
                'if [[ "$*" == *"--max_train_rows"* ]]; then\n'
                '  last=""\n'
                '  while (( "$#" )); do\n'
                '    if [[ "$1" == "--output_dir" ]]; then\n'
                '      shift\n'
                '      last="$1"\n'
                '    fi\n'
                '    shift\n'
                '  done\n'
                '  mkdir -p "$last"\n'
                '  printf "%s\\n" '
                "'{\"batch_id\":\"x\",\"group_index\":0,\"reward\":0.1,\"valid\":true,\"judge_reward\":0.1}' "
                "'{\"batch_id\":\"x\",\"group_index\":0,\"reward\":0.8,\"valid\":true,\"judge_reward\":0.8}' "
                '> "$last/reward_diagnostics.jsonl"\n'
                'fi\n',
                encoding="utf-8",
            )
            fake.chmod(0o755)
            env = os.environ.copy()
            env.update({
                "MODEL": str(base / "model"),
                "DA_DATA": str(base / "data"),
                "RUN_ROOT": str(base / "run"),
                "DA_GRPO_CKPT": str(base / "grpo"),
                "DA_PILOT_CKPT": str(base / "pilot"),
                "DA_REWARD_MODE": "global",
                "SKIP_COMPLETED": "0",
                "STAGE1_ADAPTER": "",
                "DA_MICRO_BATCH": "",
                "DA_GRAD_ACCUM": "",
                "TEST_REAL_PYTHON": sys.executable,
                "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
            })
            env.pop("GRPO_JUDGE_MODEL", None)
            for action, expected in (
                ("preflight", "--check"),
                ("audit-context", "--check"),
                ("judge", "--test_judge"),
                ("pilot", "--max_train_rows"),
                ("grpo", "--epochs"),
            ):
                with self.subTest(action=action):
                    result = subprocess.run(
                        ["bash", str(PIPELINE), action],
                        cwd=ROOT, env=env, text=True, capture_output=True,
                        timeout=20, check=False,
                    )
                    self.assertEqual(
                        result.returncode, 0,
                        result.stdout + "\n" + result.stderr,
                    )
                    self.assertIn("FAKE_PYTHON", result.stdout)
                    self.assertIn(expected, result.stdout)
                    if action in ("preflight", "pilot", "grpo"):
                        self.assertIn("--role ensure", result.stdout)
                        self.assertLess(result.stdout.index("--check"), result.stdout.index("--role ensure"))
                        if action != "preflight":
                            self.assertLess(result.stdout.index("--role ensure"), result.stdout.index("--role train"))
                    else:
                        self.assertNotIn("--role ensure", result.stdout)
                    self.assertIn("--judge_model deepseek-v4.1-flash-1017", result.stdout)
                    self.assertIn("--micro_batch_size 1", result.stdout)
                    self.assertIn("--gradient_accumulation_steps 8", result.stdout)
                    self.assertIn("--epochs 1", result.stdout)
                    self.assertIn("--judge_workers 8", result.stdout)

    def test_nonempty_overrides_are_forwarded(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "model").mkdir()
            (base / "data").mkdir()
            (base / "data/train.parquet").write_bytes(b"mock")
            bin_dir = base / "bin"
            bin_dir.mkdir()
            fake = bin_dir / "python"
            fake.write_text(
                '#!/usr/bin/env bash\n'
                'if [[ "$*" == "-m train_maestro.policy.config_options "* ]]; then exec "$TEST_REAL_PYTHON" "$@"; fi\n'
                'printf "FAKE_PYTHON %s\\n" "$*"\n',
                encoding="utf-8",
            )
            fake.chmod(0o755)
            env = os.environ.copy()
            env.update({
                "MODEL": str(base / "model"),
                "DA_DATA": str(base / "data"),
                "RUN_ROOT": str(base / "run"),
                "DA_MICRO_BATCH": "2",
                "DA_GRAD_ACCUM": "16",
                "GRPO_JUDGE_MODEL": "qwen3.7-flash",
                "GRPO_EPOCHS": "2",
                "GRPO_JUDGE_WORKERS": "3",
                "TEST_REAL_PYTHON": sys.executable,
                "STAGE1_ADAPTER": "/tmp/test-adapter",
                "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
            })
            result = subprocess.run(
                ["bash", str(PIPELINE), "preflight"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--judge_model qwen3.7-flash", result.stdout)
            self.assertIn("--micro_batch_size 2", result.stdout)
            self.assertIn("--gradient_accumulation_steps 16", result.stdout)
            self.assertIn("--stage1_adapter /tmp/test-adapter", result.stdout)
            self.assertIn("--epochs 2", result.stdout)
            self.assertIn("--judge_workers 3", result.stdout)
            self.assertIn("--micro-batch-size 2", result.stdout)
            self.assertIn("--gradient-accumulation-steps 16", result.stdout)


if __name__ == "__main__":
    unittest.main()
