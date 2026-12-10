import math
import pytest
from wardrl.rectenna import RectennaParams


@pytest.fixture
def rp():
    return RectennaParams(sensitivity_w=1e-5, saturation_w=1e-3,
                          max_efficiency=0.3, linear_gain=2.0)


def test_zero_below_sensitivity(rp):
    assert rp.dc_power_w(0.0) == 0.0
    assert rp.dc_power_w(0.5e-5) == 0.0
    assert rp.dc_power_w(1.0e-5) == 0.0


def test_monotonic_increase(rp):
    xs = [2e-5, 5e-5, 1e-4, 5e-4]
    ys = [rp.dc_power_w(x) for x in xs]
    assert all(a < b for a, b in zip(ys, ys[1:]))


def test_saturation(rp):
    very_large = 1e-2  # 10 mW input
    y_sat = rp.dc_power_w(very_large)
    assert y_sat <= rp.max_efficiency * rp.saturation_w + 1e-12
    assert y_sat > 0.0


def test_dc_energy(rp):
    assert rp.dc_energy_j(0.0, 1.0) == 0.0
    assert rp.dc_energy_j(5e-5, 2.0) == pytest.approx(2.0 * rp.dc_power_w(5e-5))


def test_negative_input_returns_zero(rp):
    assert rp.dc_power_w(-1.0) == 0.0