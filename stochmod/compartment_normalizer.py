"""Normalize SBML kinetic laws from concentration/volume semantics to count-based propensities."""

from __future__ import annotations

import re

from stochmod.model_spec import ModelSpec, ReactionContext

_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _symbols_in_formula(formula: str, known_ids: set[str]) -> list[str]:
    """Return entity ids appearing in a formula, preserving first-seen order."""
    seen: set[str] = set()
    found: list[str] = []
    for token in _TOKEN_RE.findall(formula):
        if token in known_ids and token not in seen:
            seen.add(token)
            found.append(token)
    return found


def _remove_compartment_factor(formula: str, compartment_id: str) -> str:
    """Remove a multiplicative compartment volume factor from an L3 formula string."""
    out = formula
    out = re.sub(rf"\*\s*{re.escape(compartment_id)}\b", "", out)
    out = re.sub(rf"\b{re.escape(compartment_id)}\s*\*", "", out)
    out = re.sub(r"\*\s*\*", "*", out)
    return out.strip()


def _replace_compartment_with_ratio(formula: str, law_comp: str, home_comp: str) -> str:
    """Replace compartment id with (law_comp / home_comp) for cross-compartment laws."""
    ratio = f"({law_comp}/{home_comp})"
    return re.sub(rf"\b{re.escape(law_comp)}\b", ratio, formula)


def _replace_compartment_multiply_with_divide(formula: str, compartment_id: str) -> str:
    """Replace '* compartment' with '/ compartment' for bimolecular count-based propensities."""
    out = re.sub(rf"\*\s*{re.escape(compartment_id)}\b", f"/ {compartment_id}", formula)
    out = re.sub(rf"\b{re.escape(compartment_id)}\s*\*", f"/ {compartment_id}", out)
    return out


def normalize_propensity(
    formula: str,
    spec: ModelSpec,
    reactant_species: list[str],
    modifier_species: list[str],
    *,
    species_ids: set[str] | None = None,
    compartment_ids: set[str] | None = None,
    species_compartments: dict[str, str] | None = None,
) -> str:
    """
    Convert SBML kinetic laws that multiply by compartment volume into count-based
    stochastic propensities.

    Rules (Gillespie / count-based mass-action):
    - First-order, reactant home compartment == law compartment: drop '* V'.
    - Bimolecular (>=2 reactant species in same compartment): '* V' -> '/ V'.
    - Cross-compartment first-order: '* V_law' -> '*(V_law/V_home)' for the driving species.
    """
    if not formula.strip():
        return formula

    species_ids = species_ids if species_ids is not None else set(spec.species_ids)
    compartment_ids = (
        compartment_ids if compartment_ids is not None else set(spec.compartment_ids)
    )
    species_compartments = (
        species_compartments
        if species_compartments is not None
        else spec.species_compartments
    )

    species_in_law = _symbols_in_formula(formula, species_ids)
    law_comps = _symbols_in_formula(formula, compartment_ids)
    if not law_comps:
        return formula

    driving_species = [s for s in reactant_species if s in species_in_law]
    if not driving_species:
        driving_species = [s for s in modifier_species if s in species_in_law]
    if not driving_species:
        driving_species = species_in_law

    reactants_in_law = [s for s in reactant_species if s in species_in_law]

    for law_comp in law_comps:
        # if len(reactants_in_law) >= 2:
        #     reactant_homes = {species_compartments.get(s) for s in reactants_in_law}
        #     reactant_homes.discard(None)
        #     if len(reactant_homes) == 1 and law_comp in reactant_homes:
        #         return _replace_compartment_multiply_with_divide(formula, law_comp)

        if len(driving_species) >= 1:
            home_comp = species_compartments.get(driving_species[0])
            if home_comp is None:
                continue
            if law_comp == home_comp:
                return _remove_compartment_factor(formula, law_comp)
            return _replace_compartment_with_ratio(formula, law_comp, home_comp)

        driving_homes = {species_compartments.get(s) for s in driving_species}
        driving_homes.discard(None)
        if len(driving_homes) == 1:
            home_comp = next(iter(driving_homes))
            if law_comp == home_comp:
                return _remove_compartment_factor(formula, law_comp)

    return formula


def normalize_model_propensities(
    spec: ModelSpec, reaction_contexts: list[ReactionContext]
) -> list[str]:
    """Return normalized propensity expression strings aligned with reaction order."""
    species_ids = set(spec.species_ids)
    compartment_ids = set(spec.compartment_ids)
    species_compartments = spec.species_compartments

    normalized: list[str] = []
    for ctx, raw in zip(reaction_contexts, spec.propensity_exprs, strict=True):
        normalized.append(
            normalize_propensity(
                raw,
                spec,
                reactant_species=ctx.reactant_species,
                modifier_species=ctx.modifier_species,
                species_ids=species_ids,
                compartment_ids=compartment_ids,
                species_compartments=species_compartments,
            )
        )
    return normalized
