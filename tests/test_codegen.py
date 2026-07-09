"""Tests for C code generation and compilation."""

from pathlib import Path

import numpy as np

from stochmod.codegen import generate_model_sources
from stochmod.model_builder import build_model
from stochmod.sbml_parser import parse_sbml

DATA = Path(__file__).parent / "data"


def test_generate_and_compile_decay(tmp_path):
    spec = parse_sbml(DATA / "decay.xml")
    header, source, _meta = generate_model_sources(spec)
    assert "compute_propensities" in header
    assert "propensities_out[0]" in source

    cache_dir = tmp_path / "model_cache"
    cache_dir.mkdir()
    (cache_dir / "model_api.h").write_text(header, encoding="utf-8")
    (cache_dir / "generated_model.c").write_text(source, encoding="utf-8")
    from stochmod.compiler import compile_model_library

    lib = compile_model_library(cache_dir)
    assert lib.exists()


def test_build_model_cache_reuse(tmp_path):
    cache_root = tmp_path / "cache"
    sbml = DATA / "decay.xml"
    first = build_model(sbml, cache_root=cache_root)
    second = build_model(sbml, cache_root=cache_root)
    assert first == second
    assert (first / "manifest.json").exists()
    assert np.load(first / "stoich_data.npy").shape[0] >= 1
    assert np.load(first / "stoich_indptr.npy").shape[0] == 2
