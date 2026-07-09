"""Build cached model artifacts from SBML."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stochmod.cache import (
    cache_dir_for_sbml,
    is_cache_valid,
    write_manifest,
)
from stochmod.codegen import write_generated_sources
from stochmod.compartment_normalizer import normalize_model_propensities
from stochmod.compiler import compile_model_library
from stochmod.sbml_parser import parse_sbml


def build_model(sbml_path: str | Path, cache_root: Path | None = None) -> Path:
    sbml_path = Path(sbml_path)
    cache_dir = cache_dir_for_sbml(sbml_path, cache_root)

    if is_cache_valid(cache_dir):
        return cache_dir

    spec = parse_sbml(sbml_path)
    spec.propensity_exprs = normalize_model_propensities(spec, spec.reaction_contexts)

    cache_dir.mkdir(parents=True, exist_ok=True)

    np.save(cache_dir / "stoich.npy", spec.stoich_matrix)
    np.save(cache_dir / "initial_state.npy", spec.species_init)
    np.save(cache_dir / "parameter_values.npy", spec.parameter_values)
    np.save(cache_dir / "compartment_sizes.npy", spec.compartment_sizes)

    write_generated_sources(cache_dir, spec)
    compile_model_library(cache_dir)

    manifest = {
        "sbml_path": str(sbml_path.resolve()),
        "species_ids": spec.species_ids,
        "parameter_ids": spec.parameter_ids,
        "compartment_ids": spec.compartment_ids,
        "reaction_ids": spec.reaction_ids,
        "n_species": len(spec.species_ids),
        "n_reactions": len(spec.reaction_ids),
        "n_parameters": len(spec.parameter_ids),
        "n_compartments": len(spec.compartment_ids),
        "symbol_map": spec.symbol_map,
        "propensity_exprs": spec.propensity_exprs,
    }
    write_manifest(cache_dir, manifest)
    return cache_dir


def load_arrays(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stoich = np.load(cache_dir / "stoich.npy")
    initial_state = np.load(cache_dir / "initial_state.npy")
    parameter_values = np.load(cache_dir / "parameter_values.npy")
    compartment_sizes = np.load(cache_dir / "compartment_sizes.npy")
    return stoich, initial_state, parameter_values, compartment_sizes
