import numpy as np
import pytest
from backend.app.simulator import FEATURES, SCENARIOS, WINDOW_SIZE, generate_window


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_simulator_shape_bounds_reproducibility(scenario):
    x = generate_window(scenario, seed=12)
    assert x.shape == (WINDOW_SIZE, len(FEATURES))
    assert np.all(np.isfinite(x))
    assert np.all(x[:, :2] >= 0) and np.all(x[:, :2] <= 100)
    assert np.all(x[:, 2:] >= 0)
    np.testing.assert_array_equal(x, generate_window(scenario, seed=12))
    assert not np.array_equal(x, generate_window(scenario, seed=13))


def test_invalid_scenario():
    with pytest.raises(ValueError):
        generate_window("nonexistent", seed=123)
