"""Narrow workaround for FlashInfer fd_exchange on older Python runtimes.

FlashInfer can be imported transitively by vLLM's unrelated model warmups.
The fd_ancillary return annotation is not a runtime computation; removing its
unsupported array element type is equivalent for execution.
"""
from __future__ import annotations

import array
import ast
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import tempfile

_BAD = b"def _fd_ancillary(fd: int) -> tuple[tuple[int, int, array.array[int]]]:"
_FIXED = b"def _fd_ancillary(fd: int) -> tuple[tuple[int, int, array.array]]:"


def array_annotation_supported() -> bool:
    try:
        array.array[int]
    except TypeError:
        return False
    return True


def patch_flashinfer_fd_exchange() -> Path | None:
    """Patch only the known eager annotation, once, in the active environment.

    Do not import FlashInfer (the import itself can fail), install packages,
    or rewrite unknown versions of its code. Keep a backup for restoration.
    """
    if array_annotation_supported():
        return None
    spec = find_spec("flashinfer")
    if spec is None:
        return None
    for location in spec.submodule_search_locations or ():
        candidate = Path(location) / "comm" / "fd_exchange.py"
        if candidate.is_file():
            path = candidate.resolve()
            break
    else:
        return None
    source = path.read_bytes()
    if source.count(_BAD) != 1:
        return None
    tree = ast.parse(source, filename=str(path))
    if any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
           and any(name.name == "annotations" for name in node.names)
           for node in tree.body):
        return None
    # Confirm the signature belongs to an actual top-level function, not a
    # comment or a string containing the old source text.
    if not any(isinstance(node, ast.FunctionDef) and node.name == "_fd_ancillary"
               and node.returns is not None
               and ast.unparse(node.returns) == "tuple[tuple[int, int, array.array[int]]]"
               for node in tree.body):
        return None
    fixed = source.replace(_BAD, _FIXED, 1)
    compile(fixed, str(path), "exec", dont_inherit=True)
    backup = path.with_suffix(".py.bak")
    temporary = None
    try:
        # Exclusive backup creation preserves the original on repeated runs.
        try:
            with backup.open("xb") as handle:
                handle.write(source)
        except FileExistsError:
            pass
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".maestro-fd-",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(fixed)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot patch FlashInfer annotation at {path}; use a writable "
            "training environment or an upstream-fixed FlashInfer build."
        ) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"[MAESTRO] Patched FlashInfer fd_exchange annotation: {path}; "
          f"backup={backup}", flush=True)
    return path
