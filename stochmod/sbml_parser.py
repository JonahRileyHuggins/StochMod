"""SBML model decomposition into internal ModelSpec."""

from __future__ import annotations

import re
from pathlib import Path

import libsbml
import numpy as np

from stochmod.model_spec import ModelSpec, ReactionContext, SparseCSC


class SBMLParseError(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SBMLParseError(message)

def _check_severity(document: libsbml.SBMLDocument) -> None:
    for i in range(document.getNumErrors()):
        error = document.getError(i)
        if error.getSeverity() != libsbml.LIBSBML_SEV_ERROR:
            continue
        raise SBMLParseError(error.getMessage())


def _sanitize_symbol(name: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not out or out[0].isdigit():
        out = f"id_{out}"
    return out


def _species_initial(species: libsbml.Species, compartment_size: float) -> float:
    if species.isSetInitialAmount():
        return float(species.getInitialAmount())
    if species.isSetInitialConcentration():
        return float(species.getInitialConcentration()) * compartment_size
    return 0.0


def _collect_unsupported(model: libsbml.Model) -> None:
    if model.getNumRules() > 0:
        raise SBMLParseError("AssignmentRule and RateRule are not supported in v1")
    if model.getNumEvents() > 0:
        raise SBMLParseError("Events are not supported in v1")
    if model.getNumConstraints() > 0:
        raise SBMLParseError("Algebraic constraints are not supported in v1")


def _formula_from_kinetic_law(kl: libsbml.KineticLaw, local_names: dict[str, str]) -> str:
    ast = kl.getMath()
    _require(ast is not None, "Reaction kinetic law is missing MathML")
    formula = libsbml.formulaToL3String(ast)
    for original, promoted in local_names.items():
        formula = re.sub(rf"\b{re.escape(original)}\b", promoted, formula)
    return formula


def parse_sbml(path: str | Path) -> ModelSpec:
    path = Path(path)
    reader = libsbml.SBMLReader()
    document = reader.readSBML(str(path))
    try:
        _check_severity(document)
    except SBMLParseError as e:
        raise SBMLParseError(f"Error parsing SBML file {path}: {e}") from e

    model = document.getModel()
    _require(model is not None, "SBML document has no model")
    _collect_unsupported(model)

    compartment_ids: list[str] = []
    compartment_sizes: list[float] = []
    compartment_index: dict[str, int] = {}
    for i in range(model.getNumCompartments()):
        comp = model.getCompartment(i)
        compartment_ids.append(comp.getId())
        compartment_index[comp.getId()] = i
        compartment_sizes.append(float(comp.getSize()) if comp.isSetSize() else 1.0)

    species_ids: list[str] = []
    species_init: list[float] = []
    species_index: dict[str, int] = {}
    species_compartments: dict[str, str] = {}
    for i in range(model.getNumSpecies()):
        sp = model.getSpecies(i)
        species_ids.append(sp.getId())
        species_index[sp.getId()] = i
        species_compartments[sp.getId()] = sp.getCompartment()
        comp_size = compartment_sizes[compartment_index[sp.getCompartment()]]
        species_init.append(_species_initial(sp, comp_size))

    parameter_ids: list[str] = []
    parameter_values: list[float] = []
    parameter_index: dict[str, int] = {}
    for i in range(model.getNumParameters()):
        par = model.getParameter(i)
        parameter_ids.append(par.getId())
        parameter_index[par.getId()] = i
        parameter_values.append(float(par.getValue()) if par.isSetValue() else 0.0)

    reaction_ids: list[str] = []
    propensity_exprs: list[str] = []
    reaction_contexts: list[ReactionContext] = []
    n_species = len(species_ids)
    n_reactions = model.getNumReactions()
    stoich_rows: list[int] = []
    stoich_cols: list[int] = []
    stoich_vals: list[float] = []

    symbol_map: dict[str, str] = {}
    for sid in species_ids:
        symbol_map[sid] = _sanitize_symbol(sid)
    for pid in parameter_ids:
        symbol_map[pid] = _sanitize_symbol(pid)
    for cid in compartment_ids:
        symbol_map[cid] = _sanitize_symbol(cid)

    for r_idx in range(n_reactions):
        rxn = model.getReaction(r_idx)
        reaction_ids.append(rxn.getId())

        reactant_species = [
            rxn.getReactant(j).getSpecies() for j in range(rxn.getNumReactants())
        ]
        modifier_species = [
            rxn.getModifier(j).getSpecies() for j in range(rxn.getNumModifiers())
        ]

        local_names: dict[str, str] = {}
        kl = rxn.getKineticLaw()
        _require(kl is not None, f"Reaction {rxn.getId()} has no kinetic law")
        for p_idx in range(kl.getNumParameters()):
            local = kl.getParameter(p_idx)
            promoted = _sanitize_symbol(f"{rxn.getId()}_{local.getId()}")
            local_names[local.getId()] = promoted
            if promoted not in symbol_map:
                parameter_ids.append(promoted)
                parameter_index[promoted] = len(parameter_values)
                parameter_values.append(float(local.getValue()) if local.isSetValue() else 0.0)
                symbol_map[promoted] = promoted

        raw_formula = _formula_from_kinetic_law(kl, local_names)
        propensity_exprs.append(raw_formula)
        reaction_contexts.append(
            ReactionContext(
                reaction_id=rxn.getId(),
                reactant_species=reactant_species,
                modifier_species=modifier_species,
            )
        )

        for j in range(rxn.getNumReactants()):
            sr = rxn.getReactant(j)
            s_idx = species_index[sr.getSpecies()]
            stoich_rows.append(s_idx)
            stoich_cols.append(r_idx)
            stoich_vals.append(-float(sr.getStoichiometry()))

        for j in range(rxn.getNumProducts()):
            sr = rxn.getProduct(j)
            s_idx = species_index[sr.getSpecies()]
            stoich_rows.append(s_idx)
            stoich_cols.append(r_idx)
            stoich_vals.append(float(sr.getStoichiometry()))

    stoich = SparseCSC.from_coo(
        stoich_rows,
        stoich_cols,
        stoich_vals,
        shape=(n_species, n_reactions),
    )

    spec = ModelSpec(
        species_ids=species_ids,
        parameter_ids=parameter_ids,
        compartment_ids=compartment_ids,
        reaction_ids=reaction_ids,
        species_init=np.asarray(species_init, dtype=np.float64),
        parameter_values=np.asarray(parameter_values, dtype=np.float64),
        compartment_sizes=np.asarray(compartment_sizes, dtype=np.float64),
        stoich_matrix=stoich,
        propensity_exprs=propensity_exprs,
        symbol_map=symbol_map,
        species_compartments=species_compartments,
        reaction_contexts=reaction_contexts,
    )
    return spec
