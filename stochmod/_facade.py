"""Public Python facade for StochasticModule."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stochmod.cache import read_manifest
from stochmod.log import configure_logging, get_logger
from stochmod.model_builder import build_model, load_arrays

try:
    from stochmod._stochmod_core import StochasticModule as _CoreStochasticModule
except ImportError as exc:  # pragma: no cover - extension built at install time
    raise ImportError(
        "stochmod core extension is not built. Install with `pip install .` first."
    ) from exc

logger = get_logger("facade")


class StochasticModule:
    """Constrained tau-leap simulator for SBML models."""

    def __init__(
        self,
        sbml_path: str | Path,
        cache_dir: str | Path | None = None,
        *,
        verbose: bool | None = None,
    ) -> None:
        configure_logging(verbose=verbose)
        sbml_path = Path(sbml_path)
        cache_root = Path(cache_dir) if cache_dir is not None else None
        built_dir = build_model(sbml_path, cache_root=cache_root, verbose=verbose)

        self._cache_dir = built_dir
        manifest = read_manifest(built_dir)
        stoich, initial_state, parameter_values, compartment_sizes = load_arrays(built_dir)

        self._species_names = list(manifest["species_ids"])
        self._parameter_ids = list(manifest["parameter_ids"])
        self._compartment_ids = list(manifest.get("compartment_ids", []))

        logger.info(
            "Loading core with sparse CSC stoich: shape=%s nnz=%d",
            stoich.shape,
            stoich.nnz,
        )

        self._core = _CoreStochasticModule(
            str(built_dir),
            self._species_names,
            self._parameter_ids,
            self._compartment_ids,
            initial_state.astype(np.float64),
            parameter_values.astype(np.float64),
            compartment_sizes.astype(np.float64),
            stoich.data.astype(np.float64),
            stoich.indices.astype(np.int32),
            stoich.indptr.astype(np.int32),
            int(stoich.shape[0]),
            int(stoich.shape[1]),
        )

    @property
    def species_names(self) -> list[str]:
        return list(self._species_names)

    @property
    def parameter_ids(self) -> list[str]:
        return list(self._parameter_ids)

    @property
    def initial_state(self) -> np.ndarray:
        return np.asarray(self._core.initial_state, dtype=np.float64)

    @property
    def parameter_values(self) -> np.ndarray:
        return np.asarray(self._core.parameter_values, dtype=np.float64)

    def update(self, key: str, val: float) -> None:
        self._core.update(key, float(val))

    def set_state(self, new_state_vector: np.ndarray) -> None:
        self._core.set_state(np.asarray(new_state_vector, dtype=np.float64).reshape(-1))

    def set_parameters(self, new_parameter_values: np.ndarray) -> None:
        self._core.set_parameters(np.asarray(new_parameter_values, dtype=np.float64).reshape(-1))

    def get_state(self) -> np.ndarray:
        """Return a copy of the live species amount vector."""
        return np.asarray(self._core.get_state(), dtype=np.float64)

    def advance(self, dt: float) -> np.ndarray:
        """Advance one tau-leap step of size ``dt`` without resetting state.

        Returns the new live species amount vector (copy).
        """
        return np.asarray(self._core.advance(float(dt)), dtype=np.float64)

    def run(self, start: float, stop: float, step: float) -> np.ndarray:
        result = self._core.run(float(start), float(stop), float(step))
        return np.asarray(result, dtype=np.float64)
