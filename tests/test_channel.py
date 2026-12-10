import math
import numpy as np
import pytest
from pathlib import Path

from wardrl.config import WardConfig
from wardrl.physics_config import PhysicsConfig
from wardrl.topology import build
from wardrl.ris import RisPanel, Codebook, RisState
from wardrl.channel import (
    Blocker, direct_link, effective_channel, received_power_w,
    noise_power_w, snr_linear, capacity_bps, bpsk_ber,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ctx():
    cfg = WardConfig.load(ROOT / "configs" / "synthetic_v0.yaml")
    phys = PhysicsConfig.from_open(cfg.open)
    t = build(cfg)
    panels = [RisPanel.build(r, phys) for r in t["ris"]]
    cbs = {p.ris.id: Codebook(p, phys) for p in panels}
    states = {p.ris.id: RisState(p.ris.id, k_2p4=0, k_5=0, active=True) for p in panels}
    return cfg, phys, panels, cbs, states, t


def test_friis_direct_link(ctx):
    _, phys, _, _, _, _ = ctx
    tx = np.array([0.0, 0.0, 1.0])
    rx = np.array([1.0, 0.0, 1.0])
    h = direct_link(tx, rx, "2.4GHz", phys)
    lam = phys.wavelength_m("2.4GHz")
    g_rx = 10.0 ** (phys.gw_antenna_gain_db / 20.0)
    expected = g_rx * lam / (4.0 * math.pi * 1.0)
    assert abs(abs(h) - expected) < 1e-9


def test_friis_ten_metres(ctx):
    _, phys, _, _, _, _ = ctx
    tx = np.array([0.0, 0.0, 1.0])
    rx = np.array([10.0, 0.0, 1.0])
    h = direct_link(tx, rx, "5GHz", phys)
    lam = phys.wavelength_m("5GHz")
    g_rx = 10.0 ** (phys.gw_antenna_gain_db / 20.0)
    expected = g_rx * lam / (4.0 * math.pi * 10.0)
    assert abs(abs(h) - expected) < 1e-12


def test_blocker_attenuates(ctx):
    _, phys, _, _, _, _ = ctx
    tx = np.array([10.0, 5.0, 3.3])
    rx = np.array([10.0, 2.3, 1.0])
    h_clear = direct_link(tx, rx, "2.4GHz", phys)
    b = Blocker(lo=(9.8, 3.5, 0.0), hi=(10.2, 3.8, 2.5))
    h_blocked = direct_link(tx, rx, "2.4GHz", phys, [b])
    db_ratio = 20.0 * math.log10(abs(h_blocked) / abs(h_clear))
    assert abs(db_ratio + phys.blocker_attenuation_db) < 1e-9


def test_inactive_panel_no_contribution(ctx):
    _, phys, panels, cbs, _, _ = ctx
    tx = np.array([4.0, 5.0, 3.3])
    rx = np.array([10.0, 2.3, 1.0])
    states = {p.ris.id: RisState(p.ris.id, active=False) for p in panels}
    h = effective_channel(tx, rx, "2.4GHz", phys, panels, cbs, states, [])
    h_dir = direct_link(tx, rx, "2.4GHz", phys, [])
    assert abs(h - h_dir) < 1e-12


def test_reflected_contribution_is_finite(ctx):
    _, phys, panels, cbs, states, _ = ctx
    tx = np.array([10.0, 5.0, 3.3])
    rx = np.array([10.0, 2.3, 1.0])
    h = effective_channel(tx, rx, "2.4GHz", phys, panels, cbs, states, [])
    h_dir = direct_link(tx, rx, "2.4GHz", phys, [])
    assert np.isfinite(h.real) and np.isfinite(h.imag)
    assert abs(h) >= 0.0


def test_back_of_panel_skipped(ctx):
    _, phys, panels, cbs, states, _ = ctx
    tx = np.array([13.6, 11.0, 2.5])
    rx = np.array([10.0, 5.0, 3.3])
    h = effective_channel(tx, rx, "2.4GHz", phys, panels, cbs, states, [])
    assert np.isfinite(h.real)


def test_snr_and_capacity(ctx):
    _, phys, _, _, _, _ = ctx
    n = noise_power_w(phys.bandwidth_hz("5GHz"), phys.noise_figure_db)
    assert n > 0
    snr = snr_linear(1e-10, n)
    assert snr > 0
    assert capacity_bps(snr, phys.bandwidth_hz("5GHz")) > 0.0


def test_bpsk_ber_bounds(ctx):
    assert bpsk_ber(0.0) == pytest.approx(0.5)
    assert bpsk_ber(1e6) < 1e-9


def test_path_loss_exponent_changes_scale(ctx):
    """path_loss_exponent must actually move the amplitude.

    With n=2 (default) the link matches Friis. Changing the exponent to 3 must
    scale |h| by (d0/d)^(n/2 - 1) relative to the Friis value, not leave it
    unchanged. This guards the defect found in Stage 2 CLI verification.
    """
    _, phys, _, _, _, _ = ctx
    tx = np.array([0.0, 0.0, 1.0])
    rx = np.array([5.0, 0.0, 1.0])
    h_n2 = direct_link(tx, rx, "2.4GHz", phys)

    # Build a modified physics with n=3 but everything else the same.
    from dataclasses import replace
    phys_n3 = replace(phys, path_loss_exponent=3.0)
    h_n3 = direct_link(tx, rx, "2.4GHz", phys_n3)

    d = 5.0
    d0 = phys.path_loss_ref_distance_m
    expected_ratio = (d0 / d) ** (3.0 / 2.0 - 2.0 / 2.0)  # = (1/5)^0.5
    observed_ratio = abs(h_n3) / abs(h_n2)
    assert observed_ratio == pytest.approx(expected_ratio, rel=1e-12)
    # And it must not be the identity — i.e. the field really matters.
    assert abs(observed_ratio - 1.0) > 0.1