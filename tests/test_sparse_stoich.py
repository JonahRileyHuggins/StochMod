"""Tests for sparse CSC stoichiometry helpers and simulation path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stochmod.model_builder import build_model, load_arrays
from stochmod.model_spec import SparseCSC
from stochmod.sbml_parser import parse_sbml

DATA = Path(__file__).parent / "data"

pytest.importorskip("stochmod._stochmod_core")


def test_sparse_csc_from_coo_sums_duplicates():
    csc = SparseCSC.from_coo(
        rows=[0, 0, 1],
        cols=[0, 0, 1],
        values=[-1.0, -1.0, 2.0],
        shape=(2, 2),
    )
    dense = csc.todense()
    assert dense[0, 0] == -2.0
    assert dense[1, 1] == 2.0
    assert csc.nnz == 2


def test_decay_sparse_cache_and_simulation(tmp_path):
    from stochmod import StochasticModule

    cache_root = tmp_path / "cache"
    cache_dir = build_model(DATA / "decay.xml", cache_root=cache_root)
    stoich, initial_state, _, _ = load_arrays(cache_dir)

    assert stoich.shape == (1, 1)
    assert stoich.nnz == 1
    assert stoich.todense()[0, 0] == -1.0
    assert initial_state.tolist() == [100.0]

    mod = StochasticModule(DATA / "decay.xml", cache_dir=cache_root)
    traj = mod.run(0.0, 1.0, 0.5)
    assert traj.shape == (3, 1)
    assert traj[0, 0] == 100.0
    assert traj[-1, 0] <= 100.0


def test_lrmodel_sparse_parse_nnz():
    path = DATA / "LRModel.xml"
    if not path.exists():
        pytest.skip("LRModel.xml not available")
    spec = parse_sbml(path)
    assert isinstance(spec.stoich_matrix, SparseCSC)
    assert spec.stoich_matrix.shape == (len(spec.species_ids), len(spec.reaction_ids))
    assert spec.stoich_matrix.nnz > 0
    assert spec.stoich_matrix.nnz < spec.stoich_matrix.shape[0] * spec.stoich_matrix.shape[1]
