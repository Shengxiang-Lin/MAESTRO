"""Stage1 native Trainer checkpoint lifecycle, metadata and safe resumption."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .token_cache import file_identity, tokenizer_identity

# The joint SFT objective has a new resume contract.
RESUME_SCHEMA = "maestro.stage1_sft_trainer_resume.v1"
REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors",
                  "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")


def checkpoint_step(path):
    match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", Path(path).name)
    return int(match.group(1)) if match else None


def write_manifest(directory, manifest):
    """Publish metadata last, atomically; an incomplete save is not resumable."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                            prefix=".manifest-", suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(directory / "manifest.json")
    finally:
        temporary.unlink(missing_ok=True)


def verify_native_files(directory, step):
    directory = Path(directory)
    for name in REQUIRED_FILES:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"incomplete Stage1 checkpoint: {path}")
    state = json.loads((directory / "trainer_state.json").read_text())
    if state.get("global_step") != step:
        raise ValueError("Stage1 Trainer state step mismatch")
    return state


def publish_checkpoint(directory, manifest):
    directory = Path(directory)
    step = checkpoint_step(directory)
    if step is None or manifest.get("steps") != step:
        raise ValueError("invalid Stage1 checkpoint step")
    verify_native_files(directory, step)
    write_manifest(directory, manifest)


def resume_signature(args, tokenizer, total, *, selection_digest=None):
    """Bind the optimization schedule and data; allow only retention changes."""
    data_root = Path(args.train_file).resolve().parent
    paths = {"train": args.train_file, "val": args.val_file,
             "splits": data_root / "splits.json", "summary": data_root / "summary.json"}
    cfg = {k: v for k, v in vars(args).items()
           if k not in {"resume_from_checkpoint", "save_steps", "save_total_limit",
                        "check_only", "output_dir", "config"}}
    for k in ("model", "train_file", "val_file"):
        cfg[k] = str(Path(cfg[k]).expanduser().resolve())
    identity = tokenizer_identity(tokenizer)
    if identity is None:
        raise ValueError("Stage1 checkpoint resume requires an inspectable fast tokenizer")
    tokenizer_hash = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                   ensure_ascii=False).encode()).hexdigest()
    model_config = Path(cfg["model"]) / "config.json"
    result = {"schema": RESUME_SCHEMA, "config": cfg, "total_steps": total,
              "data_sha256": {k: file_identity(p)[0] for k, p in paths.items()},
              "tokenizer_sha256": tokenizer_hash,
              "model_config_sha256": file_identity(model_config)[0]}
    if selection_digest is not None:
        result["length_filter_sha256"] = selection_digest
        result["data_sha256"]["test"] = file_identity(data_root / "test.jsonl")[0]
    return result


def select_resume(output, requested):
    """Only resume the newest checkpoint in its original unfinished run.

    Never roll back over a newer save or silently accept a partial write.
    """
    output = Path(output).expanduser().resolve()
    if not requested:
        if output.exists() and any(output.iterdir()):
            raise ValueError("nonempty checkpoint directory; use a fresh path or explicitly resume")
        return None
    if (output / "manifest.json").exists():
        raise ValueError("Stage1 run already finished; use a fresh output for a new experiment")
    candidates = sorted((p for p in output.glob("checkpoint-*")
                         if p.is_dir() and checkpoint_step(p) is not None),
                        key=checkpoint_step)
    if not candidates:
        raise ValueError("no native Stage1 checkpoint to resume")
    latest = candidates[-1].resolve()
    selected = latest if requested == "latest" else Path(requested).expanduser().resolve()
    if selected != latest:
        raise ValueError("resume must select the latest checkpoint in the same output directory")
    step = checkpoint_step(selected)
    verify_native_files(selected, step)
    manifest_path = selected / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("incomplete Stage1 checkpoint manifest; inspect or move incomplete save before retrying")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("steps") != step or manifest.get("kind") != "trainer_checkpoint"
            or manifest.get("resume_signature", {}).get("schema") != RESUME_SCHEMA):
        raise ValueError("invalid Stage1 resume manifest")
    return selected, manifest


def verify_resume(resume, signature):
    if resume is None:
        return []
    _, manifest = resume
    if manifest["resume_signature"] != signature:
        raise ValueError("Stage1 resume configuration/data/tokenizer mismatch; start a fresh run")
    return list(manifest["validation"])
