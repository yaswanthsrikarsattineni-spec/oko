import pytest
from wardrl.energy import BatteryParams, BatteryState, step


@pytest.fixture
def bp():
    return BatteryParams(capacity_j=0.5, cold_start_j=0.05, leakage_w=1e-6)


def test_zero_charge_zero_spend_leakage(bp):
    s = BatteryState(level_j=0.5, params=bp)
    out = step(s, harvested_j=0.0, spent_j=0.0, dt_s=1000.0)
    assert not out.outage and not out.overflow
    assert out.leaked_j == pytest.approx(1e-3)
    assert out.new_level_j == pytest.approx(0.499, rel=1e-9)


def test_overflow(bp):
    s = BatteryState(level_j=0.4, params=bp)
    out = step(s, harvested_j=1.0, spent_j=0.0, dt_s=1.0)
    assert out.overflow is True
    assert out.new_level_j <= bp.capacity_j


def test_outage(bp):
    s = BatteryState(level_j=0.5, params=bp)
    out = step(s, harvested_j=0.0, spent_j=1.0, dt_s=1.0)
    assert out.outage is True
    assert out.new_level_j == 0.5


def test_cold_start_flag(bp):
    s = BatteryState(level_j=0.05, params=bp)
    out = step(s, harvested_j=0.0, spent_j=0.049, dt_s=1.0)
    # Level after leakage: 0.05 - 0.049 - 1e-6 = 0.000999, below cold_start 0.05
    assert out.inactive_after is True


def test_full_cycle(bp):
    """Steady state under net positive charge plus leak, capped at capacity.

    Each interval: spend, charge, cap, leak. Once the cap engages, the next
    interval starts at capacity - leakage_w, not at capacity. Steady state
    is therefore (capacity - leakage_w), and it is reached on the first step.
    """
    s = BatteryState(level_j=0.5, params=bp)
    for _ in range(100):
        out = step(s, harvested_j=1e-3, spent_j=1e-4, dt_s=1.0)
        s = BatteryState(level_j=out.new_level_j, params=bp)
    expected = bp.capacity_j - bp.leakage_w
    assert s.level_j == pytest.approx(expected, abs=1e-12)


def test_negative_inputs_rejected(bp):
    s = BatteryState(level_j=0.5, params=bp)
    with pytest.raises(ValueError):
        step(s, harvested_j=-1e-3, spent_j=0.0, dt_s=1.0)