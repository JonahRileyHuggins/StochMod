"""SymPy-based C code generation for reaction propensities."""

from __future__ import annotations

import re
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from sympy.printing.c import C89CodePrinter

from stochmod.sbml_parser import ModelSpec


class StochmodCPrinter(C89CodePrinter):
    """Map internal indexed symbols (s0, p1, c0) directly to C array accesses."""

    def _print_Symbol(self, expr: sp.Symbol) -> str:
        name = expr.name
        if len(name) > 1 and name[0] == "s" and name[1:].isdigit():
            return f"state[{name[1:]}]"
        if len(name) > 1 and name[0] == "p" and name[1:].isdigit():
            return f"params[{name[1:]}]"
        if len(name) > 1 and name[0] == "c" and name[1:].isdigit():
            return f"compartments[{name[1:]}]"
        return super()._print_Symbol(expr)


def _expr_to_c(expr: sp.Expr) -> str:
    return StochmodCPrinter().doprint(expr)


def _build_symbol_tables(spec: ModelSpec) -> dict[str, sp.Symbol]:
    """Map SBML entity ids to internal indexed SymPy symbols."""
    id_to_sym: dict[str, sp.Symbol] = {}

    for i, sid in enumerate(spec.species_ids):
        id_to_sym[sid] = sp.Symbol(f"s{i}", real=True)

    for i, pid in enumerate(spec.parameter_ids):
        id_to_sym[pid] = sp.Symbol(f"p{i}", real=True)

    for i, cid in enumerate(spec.compartment_ids):
        id_to_sym[cid] = sp.Symbol(f"c{i}", real=True)

    return id_to_sym


def _parse_propensity(expr_str: str, id_to_sym: dict[str, sp.Symbol]) -> sp.Expr:
    local_dict = {sym.name: sym for sym in id_to_sym.values()}
    sanitized = expr_str.replace("^", "**")

    # Longest SBML ids first to avoid partial replacements in the formula text.
    for entity_id in sorted(id_to_sym, key=len, reverse=True):
        sanitized = re.sub(
            rf"\b{re.escape(entity_id)}\b",
            id_to_sym[entity_id].name,
            sanitized,
        )

    return parse_expr(sanitized, local_dict=local_dict, evaluate=True)


def generate_model_sources(spec: ModelSpec) -> tuple[str, str]:
    id_to_sym = _build_symbol_tables(spec)
    propensity_exprs = [_parse_propensity(expr, id_to_sym) for expr in spec.propensity_exprs]

    replacements, reduced_exprs = sp.cse(propensity_exprs, symbols=sp.numbered_symbols("w"))
    c_body_lines: list[str] = []

    for sym, expr in replacements:
        c_body_lines.append(f"  const double {sym} = {_expr_to_c(expr)};")

    for i, expr in enumerate(reduced_exprs):
        c_body_lines.append(f"  propensities_out[{i}] = {_expr_to_c(expr)};")
        #c_body_lines.append(f"  if (propensities_out[{i}] < 0.0) propensities_out[{i}] = 0.0;")

    header = """#pragma once

#ifdef _WIN32
#define STOCHMOD_EXPORT __declspec(dllexport)
#else
#define STOCHMOD_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

STOCHMOD_EXPORT void compute_propensities(
    const double *state,
    const double *params,
    const double *compartments,
    double *propensities_out);

#ifdef __cplusplus
}
#endif
"""

    source = f"""#include "model_api.h"
#include <math.h>

STOCHMOD_EXPORT void compute_propensities(
    const double *state,
    const double *params,
    const double *compartments,
    double *propensities_out) {{
{chr(10).join(c_body_lines)}
}}
"""
    return header, source


def write_generated_sources(cache_dir: Path, spec: ModelSpec) -> None:
    header, source = generate_model_sources(spec)
    (cache_dir / "model_api.h").write_text(header, encoding="utf-8")
    (cache_dir / "generated_model.c").write_text(source, encoding="utf-8")
