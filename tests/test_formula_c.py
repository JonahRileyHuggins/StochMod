"""Tests for direct SBML-to-C expression translation."""

import numpy as np

from stochmod.formula_c import build_entity_to_c, sbml_expr_to_c
from stochmod.model_spec import ModelSpec, SparseCSC


def _tiny_spec() -> ModelSpec:
    return ModelSpec(
        species_ids=["S"],
        parameter_ids=["k"],
        compartment_ids=["c"],
        reaction_ids=["r0"],
        species_init=np.array([1.0]),
        parameter_values=np.array([0.5]),
        compartment_sizes=np.array([2.0]),
        stoich_matrix=SparseCSC.from_coo([0], [0], [-1.0], shape=(1, 1)),
        propensity_exprs=["k * S * c"],
    )


def test_simple_mass_action():
    spec = _tiny_spec()
    entity_to_c = build_entity_to_c(spec)
    out = sbml_expr_to_c("k * S * c", entity_to_c)
    assert "params[0]" in out
    assert "state[0]" in out
    assert "compartments[0]" in out


def test_power_uses_pow():
    spec = _tiny_spec()
    entity_to_c = build_entity_to_c(spec)
    out = sbml_expr_to_c("k * S^2", entity_to_c)
    assert out == "(params[0] * pow(state[0], 2))"
