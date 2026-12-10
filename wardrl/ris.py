"""RIS panel geometry, canonical codebook, and effective reflection response.

Reference profile: elements on a rectangular grid centered on the panel, both
bands independently coded (the spec's *reference design*; a coupled codebook is
a documented sensitivity, not the default).

Code index k in [0, K) is a canonical response: reflect a broadside incident
wave toward target direction u_k. The same k applied at 2.4 GHz and 5 GHz
produces different phase vectors because wavelength differs — that is exactly
the realizable dual-band behaviour we need to test.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

from .physics_config import PhysicsConfig
from .topology import RIS


@dataclass
class RisPanel:
    ris: RIS
    n: np.ndarray          # unit normal (world)
    t1: np.ndarray         # unit tangent 1 (world)
    t2: np.ndarray         # unit tangent 2 (world)
    element_offsets: np.ndarray  # shape (N, 3), world offsets from panel centre

    @classmethod
    def build(cls, ris: RIS, physics: PhysicsConfig) -> "RisPanel":
        n = np.array(ris.normal, dtype=float)
        n = n / np.linalg.norm(n)

        # Tangent 1: projection of world x-axis onto panel plane
        xw = np.array([1.0, 0.0, 0.0])
        t1 = xw - (xw @ n) * n
        if np.linalg.norm(t1) < 1e-9:
            zw = np.array([0.0, 0.0, 1.0])
            t1 = zw - (zw @ n) * n
        t1 = t1 / np.linalg.norm(t1)
        t2 = np.cross(t1, n)
        t2 = t2 / np.linalg.norm(t2)

        Nx, Nz = physics.panel_elements_x, physics.panel_elements_z
        dx, dz = physics.panel_element_spacing_m, physics.panel_element_spacing_m
        offsets = np.zeros((Nx * Nz, 3))
        idx = 0
        for ix in range(Nx):
            for iz in range(Nz):
                ox = (ix - (Nx - 1) / 2.0) * dx
                oz = (iz - (Nz - 1) / 2.0) * dz
                offsets[idx] = ox * t1 + oz * t2
                idx += 1

        return cls(ris=ris, n=n, t1=t1, t2=t2, element_offsets=offsets)

    @property
    def centre(self) -> np.ndarray:
        return np.array(self.ris.centre, dtype=float)


def _quantize_phase(phi: float, Q: int) -> float:
    step = 2.0 * math.pi / Q
    return ((step * round(phi / step) + math.pi) % (2.0 * math.pi)) - math.pi


def _canonical_dirs(K: int, panel: RisPanel, max_deg: float = 60.0) -> list:
    m = int(round(math.sqrt(K)))
    if m * m != K:
        raise ValueError(f"K={K} is not a perfect square")
    angles = np.linspace(-max_deg, max_deg, m)
    dirs = []
    for az in angles:
        for el in angles:
            az_r, el_r = math.radians(az), math.radians(el)
            u = (math.sin(az_r) * math.cos(el_r) * panel.t1
                 + math.sin(el_r) * panel.t2
                 + math.cos(az_r) * math.cos(el_r) * panel.n)
            u = u / np.linalg.norm(u)
            dirs.append(u)
    return dirs


class Codebook:
    """Phase profiles per (code index, band). Canonical grid directions."""

    def __init__(self, panel: RisPanel, physics: PhysicsConfig):
        self.panel = panel
        self.K = physics.panel_codebook_size
        self.Q = physics.panel_phase_alphabet
        self.gamma = physics.panel_reflection_coeff
        self.target_dirs = _canonical_dirs(self.K, panel)
        self.phases: dict[str, np.ndarray] = {}
        for band, f_hz in (
            ("2.4GHz", physics.carrier_2p4_ghz_hz),
            ("5GHz", physics.carrier_5_ghz_hz),
        ):
            self.phases[band] = self._build_band(f_hz)

    def _build_band(self, f_hz: float) -> np.ndarray:
        lam = 299_792_458.0 / f_hz
        N = self.panel.element_offsets.shape[0]
        out = np.zeros((self.K, N))
        for k, u_k in enumerate(self.target_dirs):
            for i, r_n in enumerate(self.panel.element_offsets):
                raw = (2.0 * math.pi / lam) * float(r_n @ u_k - r_n @ self.panel.n)
                out[k, i] = _quantize_phase(raw, self.Q)
        return out

    def f_hz(self, band: str) -> float:
        return 299_792_458.0 / self._lam_cache[band]

    # Convenience: wavelength per band, cached lazily
    @property
    def _lam_cache(self) -> dict:
        if not hasattr(self, "__lam"):
            self.__lam = {}
        return self.__lam


@dataclass
class RisState:
    """One panel's current code pair and active flag."""
    ris_id: int
    k_2p4: int | None = None
    k_5: int | None = None
    active: bool = True

    def code_for_band(self, band: str) -> int | None:
        if not self.active:
            return None
        return self.k_2p4 if band == "2.4GHz" else self.k_5


def effective_response(
    u_in: np.ndarray,
    u_out: np.ndarray,
    k: int,
    band: str,
    panel: RisPanel,
    codebook: Codebook,
) -> complex:
    """Complex effective array amplitude for one panel at one band under code k.

    Sums Gamma * exp(j*(phase(k) + 2pi/lambda * r_n.(u_in - u_out))) over elements.
    Result is dimensionless; multiply by propagation factors outside.
    """
    f_hz = (2.437e9 if band == "2.4GHz" else 5.180e9)
    # The caller must have configured the same carriers as the codebook; use
    # the codebook's own carrier by recovering from phases (unused here).
    # We read wavelength from physics through the codebook's stored K only;
    # the caller passes matching band strings.
    lam = 299_792_458.0 / f_hz
    phases = codebook.phases[band][k]
    total = 0j
    for i, r_n in enumerate(panel.element_offsets):
        prop = (2.0 * math.pi / lam) * float(r_n @ u_in - r_n @ u_out)
        total += codebook.gamma * np.exp(1j * (phases[i] + prop))
    return total