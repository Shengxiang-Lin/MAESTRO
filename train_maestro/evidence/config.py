"""Canonical Stage1 configuration and safe shell assignments."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shlex

import yaml

from train_maestro.policy import grpo_runtime as runtime

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")

# Python CLI field -> existing environment override.
TRAINING_OPTIONS = {
    "bf16_full": "EVIDENCE_BF16_FULL",
    "epochs": "EVIDENCE_EPOCHS",
    "max_steps": "EVIDENCE_MAX_STEPS",
    "max_length": "EVIDENCE_MAX_LENGTH",
    "lr": "EVIDENCE_LR",
    "cf_weight": "EVIDENCE_CF_WEIGHT",
    "temperature": "EVIDENCE_TEMPERATURE",
    "batch_size": "EVIDENCE_BATCH_SIZE",
    "grad_accum": "EVIDENCE_GRAD_ACCUM",
    "attention_backend": "EVIDENCE_ATTN_BACKEND",
    "seed": "EVIDENCE_SEED",
    "save_steps": "EVIDENCE_SAVE_STEPS",
    "save_total_limit": "EVIDENCE_SAVE_TOTAL_LIMIT",
}


def require_keys(mapping, keys, label):
    if not isinstance(mapping, dict) or set(mapping) != set(keys):
        raise ValueError(f"Invalid Stage1 {label} configuration; expected {sorted(keys)}")


def simple_name(value):
    return isinstance(value, str) and bool(value) and value not in (".", "..") and Path(value).name == value


def load_config(path=DEFAULT_CONFIG):
    cfg = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    require_keys(cfg, ("default_profile", "paths", "profiles", "training", "data", "smoke", "runtime"), "root")
    require_keys(cfg["paths"], ("unified_dir", "split_map", "experiment_root", "data_name", "checkpoint_name"), "paths")
    required_training = set(TRAINING_OPTIONS)
    optional_training = {"transition_weight", "generation_weight"}
    if not isinstance(cfg["training"], dict) or not required_training <= set(cfg["training"]) or set(cfg["training"]) - required_training - optional_training:
        raise ValueError("Invalid Stage1 training configuration")
    if not isinstance(cfg["data"], dict) or set(cfg["data"]) not in ({"split_seed"}, {"split_seed", "variant"}) or cfg["data"].get("variant", "v7") not in ("v7", "v8"):
        raise ValueError("Invalid Stage1 data configuration")
    require_keys(cfg["smoke"], ("max_steps", "save_steps", "checkpoint_name"), "smoke")
    require_keys(cfg["runtime"], ("pythonunbuffered", "pytorch_alloc_conf", "unsloth_disable_statistics"), "runtime")
    profiles = cfg["profiles"]
    if not isinstance(profiles, dict) or cfg["default_profile"] not in profiles:
        raise ValueError("Invalid Stage1 default profile")
    for name, profile in profiles.items():
        if not simple_name(name):
            raise ValueError("Invalid Stage1 profile name")
        if not isinstance(profile, dict) or not {"model", "grpo_config"} <= set(profile) or set(profile) - {"model", "grpo_config", "runtime"}:
            raise ValueError(f"Invalid Stage1 profile {name} configuration")
        if any(not isinstance(profile[k], str) or not profile[k].strip() for k in ("model", "grpo_config")):
            raise ValueError("Invalid Stage1 profile paths")
        overrides = profile.get("runtime", {})
        if not isinstance(overrides, dict) or set(overrides) - {"unsloth_block_compile"}:
            raise ValueError(f"Invalid Stage1 profile {name} runtime configuration")
        if "unsloth_block_compile" in overrides and overrides["unsloth_block_compile"] not in ("0", "1"):
            raise ValueError("Stage1 unsloth_block_compile must be the string \"0\" or \"1\"")
    for key, value in cfg["paths"].items():
        if key == "split_map" and value == "":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid Stage1 paths.{key}")
    for value in (cfg["paths"]["data_name"], cfg["paths"]["checkpoint_name"], cfg["smoke"]["checkpoint_name"]):
        if not simple_name(value):
            raise ValueError("Invalid Stage1 output directory name")
    if cfg["paths"]["checkpoint_name"] == cfg["smoke"]["checkpoint_name"]:
        raise ValueError("Stage1 smoke output must differ from full training")
    t = cfg["training"]
    for key in ("transition_weight", "generation_weight"):
        if key in t and (cfg["data"].get("variant", "v7") != "v8" or type(t[key]) not in (int,float) or not math.isfinite(t[key]) or t[key] < 0):
            raise ValueError(f"Invalid Stage1 training.{key}")
    for key in ("epochs", "max_length", "batch_size", "grad_accum", "save_steps", "save_total_limit"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"Invalid Stage1 training.{key}")
    if type(t["max_steps"]) is not int or (t["max_steps"] != -1 and t["max_steps"] < 1):
        raise ValueError("Invalid Stage1 max_steps")
    for key in ("lr", "temperature", "cf_weight"):
        value = t[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (key != "cf_weight" and value == 0):
            raise ValueError(f"Invalid Stage1 training.{key}")
    if type(t["bf16_full"]) is not bool or t["attention_backend"] not in ("sdpa", "flash_attention_2"):
        raise ValueError("Invalid Stage1 precision/attention backend")
    for value in (t["seed"], cfg["data"]["split_seed"]):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid Stage1 seed")
    for key in ("max_steps", "save_steps"):
        if type(cfg["smoke"][key]) is not int or cfg["smoke"][key] < 1:
            raise ValueError(f"Invalid Stage1 smoke.{key}")
    if any(not isinstance(v, str) for v in cfg["runtime"].values()):
        raise ValueError("Stage1 runtime settings must be strings")
    return cfg


def dataset_values(cfg):
    """Model-independent paths for the shared CER dataset."""
    paths = cfg["paths"]
    return {
        "DA_UNIFIED_DIR": runtime.repo_path(paths["unified_dir"]),
        "DA_SPLIT_MAP": runtime.repo_path(paths["split_map"]) if paths["split_map"] else "",
        "DA_SPLIT_SEED": cfg["data"]["split_seed"],
        "EVIDENCE_VARIANT": cfg["data"].get("variant", "v7"),
        "EVIDENCE_DATA": runtime.repo_path(paths["experiment_root"]) / paths["data_name"],
    }


def profile_values(cfg, profile=None, *, smoke=False):
    name = profile or cfg["default_profile"]
    if name not in cfg["profiles"]:
        raise ValueError(f"Unknown Stage1 profile {name!r}; choose {', '.join(cfg['profiles'])}")
    chosen = cfg["profiles"][name]
    paths = cfg["paths"]
    root = runtime.repo_path(paths["experiment_root"])
    run = root / name
    model_cfg = runtime.repo_path(chosen["grpo_config"])
    shared = runtime.load_config(model_cfg)
    t = dict(cfg["training"])
    checkpoint = paths["checkpoint_name"]
    if smoke:
        t.update(max_steps=cfg["smoke"]["max_steps"], save_steps=cfg["smoke"]["save_steps"])
        checkpoint = cfg["smoke"]["checkpoint_name"]
    values = {
        **dataset_values(cfg),
        "MODEL": runtime.repo_path(chosen["model"]),
        "DA_GRPO_CONFIG": model_cfg,
        "RUN_ROOT": run,
        "EVIDENCE_CKPT": run / "checkpoints" / checkpoint,
        "GRPO_LORA_RANK": shared["model"]["lora_rank"],
        "GRPO_LORA_ALPHA": shared["model"]["lora_alpha"],
        "PYTHONUNBUFFERED": cfg["runtime"]["pythonunbuffered"],
        "PYTORCH_ALLOC_CONF": cfg["runtime"]["pytorch_alloc_conf"],
        "UNSLOTH_DISABLE_STATISTICS": cfg["runtime"]["unsloth_disable_statistics"],
        # Keep this Stage1-only setting out of the exported environment until
        # the evidence trainer is invoked (including the combined all route).
        "EVIDENCE_UNSLOTH_BLOCK_COMPILE": chosen.get("runtime", {}).get("unsloth_block_compile", ""),
    }
    values["EVIDENCE_TRANSITION_WEIGHT"] = t.get("transition_weight", 1.) if cfg["data"].get("variant") == "v8" else ""
    values["EVIDENCE_GENERATION_WEIGHT"] = t.get("generation_weight", .5) if cfg["data"].get("variant") == "v8" else ""
    values.update({env: int(t[key]) if isinstance(t[key], bool) else t[key]
                   for key, env in TRAINING_OPTIONS.items()})
    return name, values


def shell_defaults(path, profile=None, *, smoke=False):
    cfg = load_config(path)
    name, values = profile_values(cfg, profile, smoke=smoke)
    # Explicit profiles are authoritative, so old exported paths and hyperparameters
    # cannot silently mix different experiments. Unnamed invocations preserve the
    # existing environment-override workflow.
    print(f"STAGE1_PROFILE={shlex.quote(name)}")
    if profile:
        for key, value in values.items():
            print(f"{key}={shlex.quote(str(value))}")
    else:
        # Legacy RUN_ROOT explicitly relocates its data/checkpoint. Without it,
        # use the configured shared data directory and model-specific run root.
        data_name = shlex.quote(cfg["paths"]["data_name"])
        checkpoint = shlex.quote(cfg["smoke"]["checkpoint_name"] if smoke else cfg["paths"]["checkpoint_name"])
        print('if [[ -n "${RUN_ROOT:-}" ]]; then')
        print(f'  EVIDENCE_DATA=${{EVIDENCE_DATA:-"$RUN_ROOT"/{data_name}}}')
        print(f'  EVIDENCE_CKPT=${{EVIDENCE_CKPT:-"$RUN_ROOT"/checkpoints/{checkpoint}}}')
        print("fi")
        for key, value in values.items():
            # Let an explicitly empty split map select a new split.
            # LoRA defaults are resolved later from the effective GRPO config.
            if key in ("GRPO_LORA_RANK", "GRPO_LORA_ALPHA"):
                continue
            op = "-" if key == "DA_SPLIT_MAP" else ":-"
            print(f"{key}=${{{key}{op}{shlex.quote(str(value))}}}")
    print("export PYTHONUNBUFFERED PYTORCH_ALLOC_CONF UNSLOTH_DISABLE_STATISTICS")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--profile")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dataset-only", action="store_true")
    args = p.parse_args(argv)
    if args.dataset_only:
        if args.profile or args.smoke:
            p.error("--dataset-only does not take a model profile or smoke settings")
        for key, value in dataset_values(load_config(args.config)).items():
            print(f"{key}={shlex.quote(str(value))}")
        return
    shell_defaults(args.config, args.profile, smoke=args.smoke)


if __name__ == "__main__":
    main()
