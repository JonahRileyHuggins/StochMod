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
class SparseCSC:
    """Compressed sparse column stoichiometry matrix."""

    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    shape: tuple[int, int]

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def todense(self) -> np.ndarray:
        rows, cols = self.shape
        dense = np.zeros((rows, cols), dtype=np.float64)
        for col in range(cols):
            start = int(self.indptr[col])
            end = int(self.indptr[col + 1])
            for k in range(start, end):
                dense[int(self.indices[k]), col] = float(self.data[k])
        return dense

    @classmethod
    def from_coo(
        cls,
        rows: list[int] | np.ndarray,
        cols: list[int] | np.ndarray,
        values: list[float] | np.ndarray,
        shape: tuple[int, int],
    ) -> SparseCSC:
        """Build CSC from COO triplets, summing duplicates."""
        n_rows, n_cols = shape
        if len(rows) == 0:
            return cls(
                data=np.zeros(0, dtype=np.float64),
                indices=np.zeros(0, dtype=np.int32),
                indptr=np.zeros(n_cols + 1, dtype=np.int32),
                shape=shape,
            )

        row_arr = np.asarray(rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        val_arr = np.asarray(values, dtype=np.float64)

        # Sort by column, then row so duplicates are adjacent.
        order = np.lexsort((row_arr, col_arr))
        row_arr = row_arr[order]
        col_arr = col_arr[order]
        val_arr = val_arr[order]

        out_rows: list[int] = []
        out_cols: list[int] = []
        out_vals: list[float] = []
        for r, c, v in zip(row_arr.tolist(), col_arr.tolist(), val_arr.tolist()):
            if out_rows and out_rows[-1] == r and out_cols[-1] == c:
                out_vals[-1] += v
            else:
                out_rows.append(r)
                out_cols.append(c)
                out_vals.append(v)

        # Drop exact zeros after summing.
        kept = [(r, c, v) for r, c, v in zip(out_rows, out_cols, out_vals) if v != 0.0]
        if not kept:
            return cls(
                data=np.zeros(0, dtype=np.float64),
                indices=np.zeros(0, dtype=np.int32),
                indptr=np.zeros(n_cols + 1, dtype=np.int32),
                shape=shape,
            )

        out_rows, out_cols, out_vals = zip(*kept)
        data = np.asarray(out_vals, dtype=np.float64)
        indices = np.asarray(out_rows, dtype=np.int32)
        indptr = np.zeros(n_cols + 1, dtype=np.int32)
        col_counts = np.bincount(np.asarray(out_cols, dtype=np.int32), minlength=n_cols)
        indptr[1:] = np.cumsum(col_counts, dtype=np.int32)
        return cls(data=data, indices=indices, indptr=indptr, shape=shape)


@dataclass
class ModelSpec:
    species_ids: list[str]
    parameter_ids: list[str]
    compartment_ids: list[str]
    reaction_ids: list[str]
    species_init: np.ndarray
    parameter_values: np.ndarray
    compartment_sizes: np.ndarray
    stoich_matrix: SparseCSC
    propensity_exprs: list[str]
    symbol_map: dict[str, str] = field(default_factory=dict)
    species_compartments: dict[str, str] = field(default_factory=dict)
    reaction_contexts: list[ReactionContext] = field(default_factory=list)
