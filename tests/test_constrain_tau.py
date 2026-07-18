"""Non-negativity of constrained tau-leap (SingleCell-aligned)."""

from pathlib import Path

import numpy as np
import pytest

from stochmod import StochasticModule

DATA = Path(__file__).parent / "data"

pytest.importorskip("stochmod._stochmod_core")


def test_decay_never_negative(tmp_path):
    mod = StochasticModule(DATA / "decay.xml", cache_dir=tmp_path / "cache")
    mod.set_state(np.array([5.0]))
    for _ in range(200):
        out = np.asarray(mod.advance(1.0), dtype=np.float64)
        assert out.min() >= 0.0
        assert np.all(np.isfinite(out))


def test_competing_decays_never_negative(tmp_path):
    """Two fast sinks on one pool: independent caps alone can overdraw."""
    mod = StochasticModule(DATA / "compete_decay.xml", cache_dir=tmp_path / "compete")
    mod.set_state(np.array([10.0]))
    for _ in range(500):
        out = np.asarray(mod.advance(1.0), dtype=np.float64)
        assert out.shape == (1,)
        assert out[0] >= 0.0
        assert np.isfinite(out[0])
