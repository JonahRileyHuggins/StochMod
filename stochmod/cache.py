"""Cache directory management for compiled model artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

CODEGEN_VERSION = "3"
STOICH_LAYOUT_VERSION = "2"
COMPARTMENT_NORMALIZATION_VERSION = "1"
COMPILE_OPT_VERSION = "1"
CHUNKING_VERSION = "1"


def default_cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "stochmod"
    return Path.home() / ".cache" / "stochmod"


def cache_key(sbml_bytes: bytes) -> str:
    payload = (
        sbml_bytes
        + CODEGEN_VERSION.encode()
        + STOICH_LAYOUT_VERSION.encode()
        + COMPARTMENT_NORMALIZATION_VERSION.encode()
        + COMPILE_OPT_VERSION.encode()
        + CHUNKING_VERSION.encode()
    )
    return hashlib.sha256(payload).hexdigest()


def cache_dir_for_sbml(sbml_path: Path, cache_root: Path | None = None) -> Path:
    root = cache_root or default_cache_root()
    sbml_bytes = sbml_path.read_bytes()
    return root / cache_key(sbml_bytes)


def write_manifest(cache_dir: Path, manifest: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_manifest(cache_dir: Path) -> dict[str, Any]:
    return json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))


def library_path(cache_dir: Path) -> Path:
    if os.name == "nt":
        return cache_dir / "libmodel.dll"
    if sys.platform == "darwin":
        candidate = cache_dir / "libmodel.dylib"
        if candidate.exists():
            return candidate
    return cache_dir / "libmodel.so"


def is_cache_valid(cache_dir: Path) -> bool:
    if not (cache_dir / "manifest.json").exists():
        return False
    lib = library_path(cache_dir)
    if not lib.exists():
        return False
    # Prefer sparse CSC artifacts; accept legacy dense only if present.
    has_sparse = (cache_dir / "stoich_data.npy").exists() and (
        cache_dir / "stoich_indices.npy"
    ).exists() and (cache_dir / "stoich_indptr.npy").exists()
    has_dense = (cache_dir / "stoich.npy").exists()
    return has_sparse or has_dense
