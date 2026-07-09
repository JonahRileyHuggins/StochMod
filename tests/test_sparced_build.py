"""Integration tests for basic-SPARCED model build performance."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from stochmod.cache import library_path, read_manifest
from stochmod.model_builder import build_model

DATA = Path(__file__).parent / "data"
SPARCED = DATA / "basic-SPARCED-o4a.xml"

pytest.importorskip("stochmod._stochmod_core")


@pytest.mark.skipif(not SPARCED.exists(), reason="basic-SPARCED-o4a.xml not available")
def test_sparced_chunked_build_completes_quickly(tmp_path):
    cache_root = tmp_path / "sparced-cache"
    started = time.perf_counter()
    cache_dir = build_model(SPARCED, cache_root=cache_root, verbose=True)
    elapsed = time.perf_counter() - started

    manifest = read_manifest(cache_dir)
    assert manifest["n_reactions"] >= 2000
    assert manifest["codegen_chunked"] is True
    assert manifest["compile_opt"] in {"-O2", "/O2"}
    assert library_path(cache_dir).exists()

    # Full cold build should be seconds, not minutes, after direct codegen.
    assert elapsed < 120.0, f"SPARCED build took {elapsed:.1f}s"
