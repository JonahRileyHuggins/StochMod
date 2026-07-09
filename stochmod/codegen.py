"""SymPy-based C code generation for reaction propensities."""

from __future__ import annotations

import os
import re
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from sympy.printing.c import C89CodePrinter

from stochmod.formula_c import build_entity_to_c, sbml_expr_to_c
from stochmod.log import get_logger
from stochmod.model_spec import ModelSpec

logger = get_logger("codegen")

CHUNK_MARKER = "/* stochmod-codegen: chunked */"
SHARD_BLOCK_OPEN = "/*__STOCHMOD_SHARD_BLOCK__*/"
SHARD_BLOCK_CLOSE = "/*__STOCHMOD_SHARD_BLOCK_END__*/"

DEFAULT_CHUNK_THRESHOLD = 2000
DEFAULT_CHUNK_SIZE = 256

_NOINLINE_MACRO_LINES = (
    "#ifndef STOCHMOD_NOINLINE",
    "#if defined(__GNUC__) || defined(__clang__)",
    "#define STOCHMOD_NOINLINE __attribute__((noinline))",
    "#elif defined(_MSC_VER)",
    "#define STOCHMOD_NOINLINE __declspec(noinline)",
    "#else",
    "#define STOCHMOD_NOINLINE",
    "#endif",
    "#endif",
)

_PROP_SIG = (
    "const double *state, const double *params, const double *compartments, "
    "double *propensities_out"
)
_PROP_ARGS = "state, params, compartments, propensities_out"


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


def _chunk_threshold() -> int | None:
    raw = os.environ.get("STOCHMOD_CHUNK_THRESHOLD", "").strip().lower()
    if not raw:
        return DEFAULT_CHUNK_THRESHOLD
    if raw in {"off", "0", "none", "false"}:
        return None
    if raw in {"on", "true"}:
        return 1
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Ignoring invalid STOCHMOD_CHUNK_THRESHOLD=%r; using default %d",
            raw,
            DEFAULT_CHUNK_THRESHOLD,
        )
        return DEFAULT_CHUNK_THRESHOLD
    return None if value <= 0 else value


def _chunk_block_size() -> int:
    raw = os.environ.get("STOCHMOD_CHUNK_SIZE", "").strip()
    if not raw:
        return DEFAULT_CHUNK_SIZE
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Ignoring invalid STOCHMOD_CHUNK_SIZE=%r; using default %d",
            raw,
            DEFAULT_CHUNK_SIZE,
        )
        return DEFAULT_CHUNK_SIZE
    return max(1, value)


def should_chunk(n_reactions: int) -> bool:
    threshold = _chunk_threshold()
    return threshold is not None and n_reactions >= threshold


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

    for entity_id in sorted(id_to_sym, key=len, reverse=True):
        sanitized = re.sub(
            rf"\b{re.escape(entity_id)}\b",
            id_to_sym[entity_id].name,
            sanitized,
        )

    return parse_expr(sanitized, local_dict=local_dict, evaluate=True)


def _emit_flat_body(propensity_exprs: list[sp.Expr]) -> list[str]:
    replacements, reduced_exprs = sp.cse(propensity_exprs, symbols=sp.numbered_symbols("w"))
    lines: list[str] = []
    for sym, expr in replacements:
        lines.append(f"  const double {sym} = {_expr_to_c(expr)};")
    for i, expr in enumerate(reduced_exprs):
        lines.append(f"  propensities_out[{i}] = {_expr_to_c(expr)};")
    return lines


def _emit_chunked_blocks_direct(
    propensity_exprs: list[str],
    entity_to_c: dict[str, str],
    *,
    block_size: int,
) -> tuple[list[str], list[str], list[str], int]:
    """Return prototypes, block definitions, driver calls, and block count."""
    proto_lines: list[str] = []
    block_defs: list[str] = []
    call_lines: list[str] = []

    n_blocks = (len(propensity_exprs) + block_size - 1) // block_size
    width = max(3, len(str(max(n_blocks - 1, 0))))

    for block_idx, start in enumerate(range(0, len(propensity_exprs), block_size)):
        end = min(start + block_size, len(propensity_exprs))
        block_exprs = propensity_exprs[start:end]
        body_lines = [
            f"    propensities_out[{start + offset}] = {sbml_expr_to_c(expr, entity_to_c)};"
            for offset, expr in enumerate(block_exprs)
        ]

        name = f"prop_block_{block_idx:0{width}d}"
        proto_lines.append(f"void {name}({_PROP_SIG});")
        block_defs.append(SHARD_BLOCK_OPEN)
        block_defs.append(f"STOCHMOD_NOINLINE void {name}({_PROP_SIG}) {{")
        block_defs.extend(body_lines)
        block_defs.append("}")
        block_defs.append(SHARD_BLOCK_CLOSE)
        call_lines.append(f"  {name}({_PROP_ARGS});")

    return proto_lines, block_defs, call_lines, n_blocks


def _emit_chunked_blocks(
    propensity_exprs: list[sp.Expr],
    *,
    block_size: int,
) -> tuple[list[str], list[str], list[str], int]:
    """Return prototypes, block definitions, driver calls, and block count."""
    proto_lines: list[str] = []
    block_defs: list[str] = []
    call_lines: list[str] = []

    n_blocks = (len(propensity_exprs) + block_size - 1) // block_size
    width = max(3, len(str(max(n_blocks - 1, 0))))

    for block_idx, start in enumerate(range(0, len(propensity_exprs), block_size)):
        end = min(start + block_size, len(propensity_exprs))
        block_exprs = propensity_exprs[start:end]
        replacements, reduced_exprs = sp.cse(block_exprs, symbols=sp.numbered_symbols("w"))
        body_lines: list[str] = []
        for sym, expr in replacements:
            body_lines.append(f"    const double {sym} = {_expr_to_c(expr)};")
        for offset, expr in enumerate(reduced_exprs):
            body_lines.append(
                f"    propensities_out[{start + offset}] = {_expr_to_c(expr)};"
            )

        name = f"prop_block_{block_idx:0{width}d}"
        proto_lines.append(f"void {name}({_PROP_SIG});")
        block_defs.append(SHARD_BLOCK_OPEN)
        block_defs.append(f"STOCHMOD_NOINLINE void {name}({_PROP_SIG}) {{")
        block_defs.extend(body_lines)
        block_defs.append("}")
        block_defs.append(SHARD_BLOCK_CLOSE)
        call_lines.append(f"  {name}({_PROP_ARGS});")

    return proto_lines, block_defs, call_lines, n_blocks


def _model_api_header() -> str:
    return """#pragma once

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


def generate_model_sources(spec: ModelSpec) -> tuple[str, str, dict[str, object]]:
    """Return header, C source, and codegen metadata."""
    n_reactions = len(spec.propensity_exprs)
    metadata: dict[str, object] = {
        "chunked": False,
        "chunk_size": None,
        "n_blocks": 0,
        "codegen_backend": "sympy",
    }

    if should_chunk(n_reactions):
        entity_to_c = build_entity_to_c(spec)
        block_size = _chunk_block_size()
        logger.info(
            "Direct C codegen for %d reactions (%d species, %d parameters)",
            n_reactions,
            len(spec.species_ids),
            len(spec.parameter_ids),
        )
        proto_lines, block_defs, call_lines, n_blocks = _emit_chunked_blocks_direct(
            spec.propensity_exprs,
            entity_to_c,
            block_size=block_size,
        )
        metadata.update(
            {
                "chunked": True,
                "chunk_size": block_size,
                "n_blocks": n_blocks,
                "codegen_backend": "direct",
            }
        )
        logger.info(
            "Chunked codegen: %d reactions -> %d blocks of up to %d",
            n_reactions,
            n_blocks,
            block_size,
        )
        source_lines = [
            CHUNK_MARKER,
            '#include "model_api.h"',
            "#include <math.h>",
            "",
            *_NOINLINE_MACRO_LINES,
            "",
            *proto_lines,
            "",
            *block_defs,
            "",
            "STOCHMOD_EXPORT void compute_propensities(",
            "    const double *state,",
            "    const double *params,",
            "    const double *compartments,",
            "    double *propensities_out) {",
            *call_lines,
            "}",
            "",
        ]
        source = "\n".join(source_lines)
    else:
        id_to_sym = _build_symbol_tables(spec)
        logger.debug(
            "SymPy codegen for %d reactions (%d species, %d parameters)",
            n_reactions,
            len(spec.species_ids),
            len(spec.parameter_ids),
        )
        propensity_exprs = [
            _parse_propensity(expr, id_to_sym) for expr in spec.propensity_exprs
        ]
        logger.debug("Flat codegen with global CSE over %d reactions", n_reactions)
        body_lines = _emit_flat_body(propensity_exprs)
        source = (
            '#include "model_api.h"\n'
            "#include <math.h>\n\n"
            "STOCHMOD_EXPORT void compute_propensities(\n"
            "    const double *state,\n"
            "    const double *params,\n"
            "    const double *compartments,\n"
            "    double *propensities_out) {\n"
            f"{chr(10).join(body_lines)}\n"
            "}\n"
        )

    return _model_api_header(), source, metadata


def write_generated_sources(cache_dir: Path, spec: ModelSpec) -> dict[str, object]:
    header, source, metadata = generate_model_sources(spec)
    (cache_dir / "model_api.h").write_text(header, encoding="utf-8")
    (cache_dir / "generated_model.c").write_text(source, encoding="utf-8")
    metadata["source_bytes"] = len(source.encode("utf-8"))
    logger.debug("Wrote generated_model.c (%d bytes)", metadata["source_bytes"])
    return metadata
