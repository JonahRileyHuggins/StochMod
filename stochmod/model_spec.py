"""Shared model datatypes for SBML decomposition and normalization."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ReactionContext:
    reaction_id: str
    reactant_species: list[str] = field(default_factory=list)
    modifier_species: list[str] = field(default_factory=list)


@dataclass
class ModelSpec:
    species_ids: list[str]
    parameter_ids: list[str]
    compartment_ids: list[str]
    reaction_ids: list[str]
    species_init: np.ndarray
    parameter_values: np.ndarray
    compartment_sizes: np.ndarray
    stoich_matrix: np.ndarray
    propensity_exprs: list[str]
    symbol_map: dict[str, str] = field(default_factory=dict)
    species_compartments: dict[str, str] = field(default_factory=dict)
    reaction_contexts: list[ReactionContext] = field(default_factory=list)
