# stochmod

SBML stochastic simulator using a Tau Leap-like alorithm adapted from SPARCED model simulation.

`stochmod` ingests SBML models in Python, generates per-model C propensity code, compiles it into a cached shared library, and runs simulation through a pybind11 core.

## Requirements

- Python 3.10+
- A C compiler (`gcc`, `clang`, or MSVC `cl`) for **first-time model builds**
- CMake 3.18+ (for installing the Python extension)

## Install

```bash
pip install .
```

For development:

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
from stochmod import StochasticModule

mod = StochasticModule("model.xml")
traj = mod.run(start=0.0, stop=10.0, step=0.1)  # shape: (n_steps, n_species)

print(mod.species_names)
print(mod.parameter_ids)
print(mod.initial_state)
print(mod.parameter_values)

mod.update("k1", 0.5)
mod.set_state([100.0, 0.0])
mod.set_parameters([0.1, 1.0])
```

Trajectory columns follow `mod.species_names` index order. Row 0 is the initial state.

## Cache

Compiled model libraries are stored under:

- `$HOME/.cache/stochmod/<hash>/` (default)
- or a custom cache root via `StochasticModule(sbml_path, cache_dir="/path/to/cache/root")`

Each cache entry contains stoichiometry arrays, generated C sources, and `libmodel.so` / `libmodel.dll`.

## SBML support (v1)

- SBML Level 3 Version 2 kinetic models
- Species, parameters, compartments, reactions with MathML kinetic laws
- Species amounts used as-is from SBML (`initialAmount` or `initialConcentration * compartment size`)

Not supported in v1: events, assignment/rate rules, algebraic constraints.

## API

| Method / property | Description |
|---|---|
| `StochasticModule(sbml_path, cache_dir=None)` | Parse SBML, build/load cached model |
| `run(start, stop, step)` | Simulate; returns `[n_steps, n_species]` NumPy array |
| `update(key, val)` | Update species, parameter, or compartment by SBML id |
| `set_state(vector)` | Replace all species amounts |
| `set_parameters(vector)` | Replace all parameter values |
| `species_names` | Species ids in column order |
| `parameter_ids` | Global parameter ids |
| `initial_state` | Current species amount vector |
| `parameter_values` | Current parameter vector |

## Tests

```bash
pytest
```
