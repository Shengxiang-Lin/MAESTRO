"""Content-addressed, atomic local cache of fully boundary-checked token pairs."""
from __future__ import annotations

import gzip
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tqdm.auto import tqdm

# Bump when token construction, validation or the serialized record changes.
CACHE_VERSION = "maestro.cer_tokens.v1"


def file_identity(path):
    """Hash raw data and count lines, without materializing the JSONL in memory."""
    digest = sha256()
    count = 0
    with Path(path).open("rb") as f:
        for line in f:
            digest.update(line)
            count += 1
    return digest.hexdigest(), count


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def tokenizer_identity(tokenizer):
    """Only cache fast tokenizers with an inspectable full backend and template."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    template = getattr(tokenizer, "chat_template", None)
    if backend is None or not template:
        return None
    # The backend contains vocabulary, merges, normalizer, pre-tokenizer,
    # post-processor and added token definitions. Padding/truncation are disabled
    # for our calls; ignore transient backend state left by previous calls.
    configuration = json.loads(backend.to_str())
    configuration.pop("padding", None)
    configuration.pop("truncation", None)
    return {
        "backend": configuration,
        "template": template,
        "class": type(tokenizer).__module__ + "." + type(tokenizer).__qualname__,
        "special_tokens": getattr(tokenizer, "special_tokens_map", {}),
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "add_bos_token": getattr(tokenizer, "add_bos_token", None),
        "add_eos_token": getattr(tokenizer, "add_eos_token", None),
        "transformers": _version("transformers"),
        "tokenizers": _version("tokenizers"),
    }


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def cache_path(directory, path, *, source_hash, tokenizer, schema, split, mapping):
    identity = tokenizer_identity(tokenizer)
    if directory is None or identity is None:
        return None
    key = _digest({"version": CACHE_VERSION, "source": source_hash,
                   "tokenizer": identity, "schema": schema,
                   "split": split, "mapping": mapping})
    return Path(directory) / f"{Path(path).stem}-{key}.jsonl.gz"


def _decode_pair(pair):
    """JSON has no tuples; restore the in-memory sequence interface exactly."""
    if set(pair) != {"clean", "untrusted"}:
        raise ValueError("invalid cached pair")
    for side, item in pair.items():
        if item["side"] != side or type(item["rank"]) is not bool:
            raise ValueError("invalid cached direction")
        expected = {"supported", "counterfactual"} if item["rank"] else {"supported"}
        if set(item["candidates"]) != expected:
            raise ValueError("invalid cached candidates")
        for key, sequence in item["candidates"].items():
            ids, prefix = sequence
            if (not isinstance(ids, list) or type(prefix) is not int
                    or not 0 < prefix < len(ids)):
                raise ValueError("invalid cached token boundary")
            item["candidates"][key] = (ids, prefix)
        from .continuation import validate_cached_continuation
        if "continuation" not in item or item["continuation"] is None:
            raise ValueError("missing cached continuation")
        validate_cached_continuation(item)
    return pair


def read_cache(path, count, label):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = json.loads(f.readline())
        if header != {"version": CACHE_VERSION, "count": count, "key": path.name}:
            raise ValueError("invalid cache header")
        pairs = [_decode_pair(json.loads(line)) for line in tqdm(
            f, total=count, desc=f"Load cached CER {label}", unit="pair", dynamic_ncols=True)]
    if len(pairs) != count:
        raise ValueError("incomplete token cache")
    return pairs


def load_or_build(path, *, tokenizer, schema, split, mapping, directory, build):
    """Cache all verified directions, independent of max_length and CF weight.

    Cache files contain only local token data, never executable pickle objects.
    A corrupt cache is rebuilt; failed builds cannot publish a partial file.
    """
    path = Path(path)
    source_hash, count = file_identity(path)
    label = split or path.stem
    destination = cache_path(directory, path, source_hash=source_hash,
                             tokenizer=tokenizer, schema=schema, split=split, mapping=mapping)
    if destination is not None and destination.is_file():
        try:
            pairs = read_cache(destination, count, label)
        except (OSError, EOFError, ValueError, TypeError, KeyError) as exc:
            print(f"[MAESTRO/Stage1] Invalid token cache {label}: {exc}; rebuilding", flush=True)
        else:
            print(f"[MAESTRO/Stage1] Token cache HIT {label}: {destination}", flush=True)
            return pairs, True
    if destination is not None:
        print(f"[MAESTRO/Stage1] Token cache MISS {label}: {destination}", flush=True)
    else:
        print(f"[MAESTRO/Stage1] Tokenizing {label} (disk cache disabled)", flush=True)
    with path.open(encoding="utf-8") as f:
        pairs = list(build(tqdm(f, total=count, desc=f"Tokenize CER {label}",
                                unit="pair", dynamic_ncols=True)))
    if len(pairs) != count or file_identity(path) != (source_hash, count):
        raise ValueError("CER source changed during tokenization")
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, prefix=".cer-", suffix=".tmp",
                                delete=False) as f:
            temporary = Path(f.name)
        try:
            with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as f:
                f.write(json.dumps({"version": CACHE_VERSION, "count": count,
                                    "key": destination.name}) + "\n")
                for pair in tqdm(pairs, desc=f"Save token cache {label}",
                                 unit="pair", dynamic_ncols=True):
                    f.write(json.dumps(pair, separators=(",", ":")) + "\n")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return pairs, False
