"""Tests for compartment-aware propensity normalization."""

from __future__ import annotations

import numpy as np

from stochmod.compartment_normalizer import normalize_propensity
from stochmod.model_spec import ModelSpec, SparseCSC


def _lr_spec() -> ModelSpec:
    return ModelSpec(
        species_ids=[
            "cyt_prot__LIGAND_",
            "cyt_prot__RECEPTOR_",
            "cyt_prot__LIGAND__RECEPTOR_",
            "nuc_gene_a__LIGAND_",
            "nuc_gene_i__LIGAND_",
            "nuc_gene_a__RECEPTOR_",
            "nuc_gene_i__RECEPTOR_",
            "cyt_mrna__LIGAND_",
            "cyt_mrna__RECEPTOR_",
        ],
        parameter_ids=["kGac1_1"],
        compartment_ids=["Cytoplasm", "Nucleus"],
        reaction_ids=["vGac1"],
        species_init=np.zeros(9),
        parameter_values=np.array([0.0005]),
        compartment_sizes=np.array([5.25e-12, 1.75e-12]),
        stoich_matrix=SparseCSC.from_coo([], [], [], shape=(9, 1)),
        propensity_exprs=["kGac1_1 * nuc_gene_i__LIGAND_ * Nucleus"],
        species_compartments={
            "nuc_gene_i__LIGAND_": "Nucleus",
            "nuc_gene_a__LIGAND_": "Nucleus",
            "cyt_prot__LIGAND_": "Cytoplasm",
            "cyt_prot__RECEPTOR_": "Cytoplasm",
            "cyt_prot__LIGAND__RECEPTOR_": "Cytoplasm",
        },
    )


def test_same_compartment_first_order_drops_volume():
    spec = _lr_spec()
    out = normalize_propensity(
        "kGac1_1 * nuc_gene_i__LIGAND_ * Nucleus",
        spec,
        reactant_species=["nuc_gene_i__LIGAND_"],
        modifier_species=[],
    )
    assert out == "kGac1_1 * nuc_gene_i__LIGAND_"
    assert "Nucleus" not in out


def test_bimolecular_same_compartment_drops_volume():
    spec = _lr_spec()
    out = normalize_propensity(
        "kLR1_1 * cyt_prot__LIGAND_ * cyt_prot__RECEPTOR_ * Cytoplasm",
        spec,
        reactant_species=["cyt_prot__LIGAND_", "cyt_prot__RECEPTOR_"],
        modifier_species=[],
    )
    assert out == "kLR1_1 * cyt_prot__LIGAND_ * cyt_prot__RECEPTOR_"
    assert "Cytoplasm" not in out


def test_cross_compartment_uses_volume_ratio():
    spec = _lr_spec()
    out = normalize_propensity(
        "kTC1_1 * nuc_gene_a__LIGAND_ * Cytoplasm",
        spec,
        reactant_species=[],
        modifier_species=["nuc_gene_a__LIGAND_"],
    )
    assert out == "kTC1_1 * nuc_gene_a__LIGAND_ * (Cytoplasm/Nucleus)"


def test_lrmodel_parse_normalizes_compartments():
    from pathlib import Path

    from stochmod.compartment_normalizer import normalize_model_propensities
    from stochmod.sbml_parser import parse_sbml

    path = Path(__file__).parent / "data" / "LRModel.xml"
    if not path.exists():
        return

    spec = parse_sbml(path)
    normalized = normalize_model_propensities(spec, spec.reaction_contexts)
    assert any("Nucleus" not in expr or "(Cytoplasm/Nucleus)" in expr for expr in normalized)
    assert not any("* Nucleus" in expr for expr in normalized if "nuc_gene" in expr)
