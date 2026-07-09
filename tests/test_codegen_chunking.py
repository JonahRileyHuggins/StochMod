"""Tests for chunked propensity codegen."""

from __future__ import annotations

import numpy as np

from stochmod.codegen import (
    CHUNK_MARKER,
    SHARD_BLOCK_OPEN,
    generate_model_sources,
    should_chunk,
)
from stochmod.model_spec import ModelSpec, SparseCSC


def _synthetic_spec(n_reactions: int) -> ModelSpec:
    species_ids = [f"S{i}" for i in range(3)]
    parameter_ids = ["k"]
    compartment_ids = ["c"]
    reaction_ids = [f"r{i}" for i in range(n_reactions)]
    return ModelSpec(
        species_ids=species_ids,
        parameter_ids=parameter_ids,
        compartment_ids=compartment_ids,
        reaction_ids=reaction_ids,
        species_init=np.array([1.0, 2.0, 3.0]),
        parameter_values=np.array([0.5]),
        compartment_sizes=np.array([1.0]),
        stoich_matrix=SparseCSC.from_coo([], [], [], shape=(3, n_reactions)),
        propensity_exprs=[f"k * S{i % 3}" for i in range(n_reactions)],
    )


def test_should_chunk_at_default_threshold():
    assert not should_chunk(1999)
    assert should_chunk(2000)


def test_chunked_source_has_blocks_and_driver():
    spec = _synthetic_spec(2500)
    _, source, meta = generate_model_sources(spec)

    assert meta["chunked"] is True
    assert meta["codegen_backend"] == "direct"
    assert meta["n_blocks"] == 10
    assert CHUNK_MARKER in source
    assert SHARD_BLOCK_OPEN in source
    assert "prop_block_000" in source
    assert "prop_block_009" in source
    assert "propensities_out[2499]" in source
    assert "STOCHMOD_NOINLINE" in source


def test_flat_source_for_small_models():
    spec = _synthetic_spec(10)
    _, source, meta = generate_model_sources(spec)

    assert meta["chunked"] is False
    assert CHUNK_MARKER not in source
    assert SHARD_BLOCK_OPEN not in source
    assert "propensities_out[0]" in source
