"""Per-band direct and reflected links, and MAC-independent reception primitives."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Iterable
import numpy as np

from .physics_config import PhysicsConfig
from .ris import RisPanel, Codebook, RisState, effective_response
from .geometry import segment_hits_aabb


@dataclass
class Blocker:
    lo: tuple
    hi: tuple


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _segment_attenuation(p0, p1, blockers: Iterable[Blocker], atten_db: float) -> float:
    """Linear amplitude multiplier; each blocker crossing applies 10^(-atten_db/20)."""
    mult = 1.0
    for b in blockers:
        if segment_hits_aabb(tuple(p0), tuple(p1), b.lo, b.hi):
            mult *= 10.0 ** (-atten_db / 20.0)
    return mult


def _leg_amplitude(d_m: float, lam_m: float, physics: PhysicsConfig) -> float:
    """Log-distance amplitude factor at distance d, referenced to d_0.

    For (n=2, d_0=1) this is exactly the Friis factor lambda/(4 pi d).
    """
    d0 = physics.path_loss_ref_distance_m
    n = physics.path_loss_exponent
    return (lam_m / (4.0 * math.pi * d0)) * (d0 / d_m) ** (n / 2.0)


def direct_link(
    tx: np.ndarray,
    rx: np.ndarray,
    band: str,
    physics: PhysicsConfig,
    blockers: Iterable[Blocker] = (),
) -> complex:
    """Complex channel gain h such that p_rx = EIRP * |h|^2.

    Isotropic TX assumed (EIRP already includes the TX antenna gain).
    Receiver antenna gain from physics.gw_antenna_gain_db is applied here.
    Path-loss exponent and reference distance come from physics.
    """
    d = float(np.linalg.norm(rx - tx))
    if d < 1e-9:
        raise ValueError("tx and rx coincide; direct link undefined")
    lam = physics.wavelength_m(band)
    g_rx = 10.0 ** (physics.gw_antenna_gain_db / 20.0)
    att = _segment_attenuation(tx, rx, blockers, physics.blocker_attenuation_db)
    phase = np.exp(-1j * (2.0 * math.pi / lam) * d)
    return g_rx * _leg_amplitude(d, lam, physics) * att * phase


def reflected_link(
    tx: np.ndarray,
    rx: np.ndarray,
    panel: RisPanel,
    state: RisState,
    band: str,
    codebook: Codebook,
    physics: PhysicsConfig,
    blockers: Iterable[Blocker] = (),
) -> complex:
    """Complex channel contribution of ONE panel's reflected path."""
    k = state.code_for_band(band)
    if k is None:
        return 0j + 0j
    if k < 0 or k >= codebook.K:
        raise ValueError(f"RIS{panel.ris.id} code {k} outside [0, {codebook.K})")

    centre = panel.centre
    u_in = _unit(tx - centre)
    u_out = _unit(rx - centre)
    if float(u_in @ panel.n) <= 0.0 or float(u_out @ panel.n) <= 0.0:
        return 0j + 0j  # one endpoint on the back of the panel

    d1 = float(np.linalg.norm(tx - centre))
    d2 = float(np.linalg.norm(rx - centre))
    lam = physics.wavelength_m(band)
    g_rx = 10.0 ** (physics.gw_antenna_gain_db / 20.0)

    A = effective_response(u_in, u_out, k, band, panel, codebook)

    att1 = _segment_attenuation(tx, centre, blockers, physics.blocker_attenuation_db)
    att2 = _segment_attenuation(centre, rx, blockers, physics.blocker_attenuation_db)

    prop = np.exp(-1j * (2.0 * math.pi / lam) * (d1 + d2))
    return (g_rx * A * _leg_amplitude(d1, lam, physics) * _leg_amplitude(d2, lam, physics)
            * att1 * att2 * prop)


def effective_channel(
    tx: np.ndarray,
    rx: np.ndarray,
    band: str,
    physics: PhysicsConfig,
    panels: list,
    codebooks: dict,
    states: dict,
    blockers: Iterable[Blocker] = (),
) -> complex:
    """Sum of direct + all reachable panel reflections for one (tx, rx, band)."""
    h = direct_link(tx, rx, band, physics, blockers)
    for panel in panels:
        h += reflected_link(tx, rx, panel, states[panel.ris.id],
                            band, codebooks[panel.ris.id], physics, blockers)
    return h


# ---- Reception primitives (MAC-independent) ----

def received_power_w(eirp_w: float, h: complex) -> float:
    return eirp_w * (h.real ** 2 + h.imag ** 2)


def noise_power_w(bandwidth_hz: float, noise_figure_db: float, temperature_k: float = 290.0) -> float:
    k_B = 1.380649e-23
    return k_B * temperature_k * bandwidth_hz * 10.0 ** (noise_figure_db / 10.0)


def snr_linear(p_rx_w: float, noise_w: float) -> float:
    return p_rx_w / noise_w


def capacity_bps(snr: float, bandwidth_hz: float) -> float:
    if snr <= 0.0:
        return 0.0
    return bandwidth_hz * math.log2(1.0 + snr)


def bpsk_ber(snr: float) -> float:
    """BPSK BER = Q(sqrt(2 SNR)) = 0.5 * erfc(sqrt(SNR))."""
    if snr <= 0.0:
        return 0.5
    return 0.5 * math.erfc(math.sqrt(snr))


def bpsk_packet_success(snr: float, n_bits: int) -> float:
    return (1.0 - bpsk_ber(snr)) ** n_bits