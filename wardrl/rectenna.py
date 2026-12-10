"""Nonlinear rectenna DC curve.

Reference model (sensitivity s, saturation p_sat, max efficiency eta, beta):
    P_dc(P_rf) = 0                                       if P_rf <= s
    P_dc(P_rf) = eta * (P_rf - s) / (1 + (P_rf - s)/p_sat)   otherwise
It saturates smoothly to eta * p_sat as P_rf grows; small-signal slope is
eta / p_sat. All units are watts in, watts out.
"""
from __future__ import annotations
from dataclasses import dataclass
from .physics_config import PhysicsConfig


@dataclass(frozen=True)
class RectennaParams:
    sensitivity_w: float
    saturation_w: float
    max_efficiency: float
    linear_gain: float

    @classmethod
    def from_physics(cls, p: PhysicsConfig) -> "RectennaParams":
        return cls(
            sensitivity_w=p.rectenna_sensitivity_w,
            saturation_w=p.rectenna_saturation_w,
            max_efficiency=p.rectenna_max_efficiency,
            linear_gain=p.rectenna_linear_gain,
        )

    def dc_power_w(self, p_rf_w: float) -> float:
        if p_rf_w <= self.sensitivity_w:
            return 0.0
        dp = p_rf_w - self.sensitivity_w
        return self.max_efficiency * dp / (1.0 + dp / self.saturation_w)

    def dc_energy_j(self, p_rf_w: float, dt_s: float) -> float:
        return self.dc_power_w(p_rf_w) * dt_s