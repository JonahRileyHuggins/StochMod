"""Tests for SBML decomposition."""

from pathlib import Path

import numpy as np

from stochmod.model_spec import SparseCSC
from stochmod.sbml_parser import parse_sbml

DATA = Path(__file__).parent / "data"


def test_parse_decay_model():
    spec = parse_sbml(DATA / "decay.xml")

    assert spec.species_ids == ["S"]
    assert spec.parameter_ids == ["k"]
    assert spec.compartment_ids == ["c"]
    assert spec.reaction_ids == ["decay_rxn"]
    assert spec.species_init.tolist() == [100.0]
    assert spec.parameter_values.tolist() == [0.1]
    assert spec.compartment_sizes.tolist() == [1.0]
    assert isinstance(spec.stoich_matrix, SparseCSC)
    assert spec.stoich_matrix.shape == (1, 1)
    assert spec.stoich_matrix.nnz == 1
    assert spec.stoich_matrix.todense()[0, 0] == -1.0
    assert len(spec.propensity_exprs) == 1
    assert "k" in spec.propensity_exprs[0]
    assert "S" in spec.propensity_exprs[0]
