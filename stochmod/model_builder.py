"""Build cached model artifacts from SBML."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from stochmod.build_lock import compile_lock
from stochmod.cache import (
    cache_dir_for_sbml,
    is_cache_valid,
    write_manifest,
)
from stochmod.codegen import write_generated_sources
from stochmod.compartment_normalizer import normalize_model_propensities
from stochmod.compiler import compile_model_library, resolve_compile_opt_flag
from stochmod.log import configure_logging, get_logger, timed_phase
from stochmod.model_spec import SparseCSC
from stochmod.sbml_parser import parse_sbml

logger = get_logger("model_builder")


def build_model(
    sbml_path: str | Path,
    cache_root: Path | None = None,
    *,
    verbose: bool | None = None,
) -> Path:
    configure_logging(verbose=verbose)
    sbml_path = Path(sbml_path)
    cache_dir = cache_dir_for_sbml(sbml_path, cache_root)

    if is_cache_valid(cache_dir):
        logger.info("Using cached model artifacts: %s", cache_dir)
        return cache_dir

    # Exclusive lock so parallel workers (e.g. Benchtop cores) compile once.
    with compile_lock(cache_dir):
        if is_cache_valid(cache_dir):
            logger.info("Using cached model artifacts: %s", cache_dir)
            return cache_dir

        logger.info("Building model from %s", sbml_path.resolve())
        logger.debug("Cache directory: %s", cache_dir)

        with timed_phase("SBML parse", logger=logger):
            spec = parse_sbml(sbml_path)

        logger.info(
            "Parsed model: %d species, %d reactions, %d parameters, %d compartments",
            len(spec.species_ids),
            len(spec.reaction_ids),
            len(spec.parameter_ids),
            len(spec.compartment_ids),
        )
        logger.info(
            "Sparse stoichiometry: shape=%s nnz=%d (%.4f%% dense)",
            spec.stoich_matrix.shape,
            spec.stoich_matrix.nnz,
            100.0
            * spec.stoich_matrix.nnz
            / max(1, spec.stoich_matrix.shape[0] * spec.stoich_matrix.shape[1]),
        )

        with timed_phase("Compartment normalization", logger=logger):
            spec.propensity_exprs = normalize_model_propensities(
                spec, spec.reaction_contexts
            )

        cache_dir.mkdir(parents=True, exist_ok=True)

        with timed_phase("Array serialization", logger=logger):
            np.save(cache_dir / "stoich_data.npy", spec.stoich_matrix.data)
            np.save(cache_dir / "stoich_indices.npy", spec.stoich_matrix.indices)
            np.save(cache_dir / "stoich_indptr.npy", spec.stoich_matrix.indptr)
            np.save(cache_dir / "initial_state.npy", spec.species_init)
            np.save(cache_dir / "parameter_values.npy", spec.parameter_values)
            np.save(cache_dir / "compartment_sizes.npy", spec.compartment_sizes)

        with timed_phase("C code generation", logger=logger):
            codegen_meta = write_generated_sources(cache_dir, spec)

        n_reactions = len(spec.reaction_ids)
        source_size = int(codegen_meta["source_bytes"])
        compile_opt = resolve_compile_opt_flag(
            n_reactions,
            source_size,
            is_msvc=(os.name == "nt"),
            chunked=bool(codegen_meta.get("chunked")),
        )

        with timed_phase("Model library compile", logger=logger):
            compile_model_library(cache_dir, n_reactions=n_reactions)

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
            "compile_opt": compile_opt,
            "generated_source_bytes": source_size,
            "codegen_chunked": codegen_meta.get("chunked", False),
            "codegen_chunk_size": codegen_meta.get("chunk_size"),
            "codegen_n_blocks": codegen_meta.get("n_blocks", 0),
            "codegen_backend": codegen_meta.get("codegen_backend"),
            "stoich_format": "csc",
            "stoich_nnz": spec.stoich_matrix.nnz,
            "stoich_shape": list(spec.stoich_matrix.shape),
        }
        write_manifest(cache_dir, manifest)
        logger.info("Model build complete: %s", cache_dir)
        return cache_dir


def load_arrays(
    cache_dir: Path,
) -> tuple[SparseCSC, np.ndarray, np.ndarray, np.ndarray]:
    """Load sparse stoichiometry and dense state/parameter arrays from cache."""
    manifest = None
    try:
        from stochmod.cache import read_manifest

        manifest = read_manifest(cache_dir)
    except Exception:
        manifest = None

    initial_state = np.load(cache_dir / "initial_state.npy")
    parameter_values = np.load(cache_dir / "parameter_values.npy")
    compartment_sizes = np.load(cache_dir / "compartment_sizes.npy")

    data_path = cache_dir / "stoich_data.npy"
    if data_path.exists():
        data = np.load(data_path)
        indices = np.load(cache_dir / "stoich_indices.npy")
        indptr = np.load(cache_dir / "stoich_indptr.npy")
        if manifest and "stoich_shape" in manifest:
            shape = (int(manifest["stoich_shape"][0]), int(manifest["stoich_shape"][1]))
        else:
            n_species = int(initial_state.shape[0])
            n_reactions = int(indptr.shape[0] - 1)
            shape = (n_species, n_reactions)
        stoich = SparseCSC(
            data=np.asarray(data, dtype=np.float64),
            indices=np.asarray(indices, dtype=np.int32),
            indptr=np.asarray(indptr, dtype=np.int32),
            shape=shape,
        )
    else:
        # Legacy dense cache fallback for older artifacts.
        dense = np.load(cache_dir / "stoich.npy")
        rows, cols = np.nonzero(dense)
        vals = dense[rows, cols]
        stoich = SparseCSC.from_coo(rows, cols, vals, shape=dense.shape)

    return stoich, initial_state, parameter_values, compartment_sizes
