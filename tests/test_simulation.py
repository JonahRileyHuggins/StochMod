"""Integration tests for simulation."""

from pathlib import Path

import numpy as np
import pytest

from stochmod import StochasticModule

DATA = Path(__file__).parent / "data"


pytest.importorskip("stochmod._stochmod_core")


def test_stochastic_module_api(tmp_path):
    mod = StochasticModule(DATA / "decay.xml", cache_dir=tmp_path / "cache")

    assert mod.species_names == ["S"]
    assert mod.parameter_ids == ["k"]
    assert mod.initial_state.tolist() == [100.0]
    assert mod.parameter_values.tolist() == [0.1]

    traj = mod.run(start=0.0, stop=1.0, step=0.5)
    assert traj.shape == (3, 1)
    assert traj[0, 0] == 100.0
    assert traj[-1, 0] <= 100.0

    mod.update("k", 0.2)
    assert mod.parameter_values.tolist() == [0.2]

    mod.set_state(np.array([50.0]))
    assert mod.initial_state.tolist() == [50.0]

    mod.set_parameters(np.array([0.05]))
    assert mod.parameter_values.tolist() == [0.05]


def test_lrmodel_simulation_completes(tmp_path):
    lr_path = DATA / "LRModel.xml"
    if not lr_path.exists():
        pytest.skip("LRModel.xml not available")

    mod = StochasticModule(lr_path, cache_dir=tmp_path / "lr_cache")
    traj = mod.run(start=0.0, stop=10.0, step=0.1)

    assert traj.shape == (101, len(mod.species_names))
    assert np.all(np.isfinite(traj))
