"""Physics parameters loaded from the profile's `open:` block.

Every value is ILLUSTRATIVE until replaced by a measured or sourced one.
All units are stated in the field comment. No defaults are invented silently:
missing fields raise.
"""
from __future__ import annotations
import math
from dataclasses import dataclass


SPEED_OF_LIGHT_M_S = 299_792_458.0


@dataclass(frozen=True)
class PhysicsConfig:
    # RIS
    panel_elements_x: int
    panel_elements_z: int
    panel_element_spacing_m: float
    panel_reflection_coeff: float            # amplitude, 0..1
    panel_phase_alphabet: int                # Q in {2,4,8}
    panel_codebook_size: int                 # K, must be perfect square

    # Carriers
    carrier_2p4_ghz_hz: float
    carrier_5_ghz_hz: float
    bandwidth_2p4_hz: float
    bandwidth_5_hz: float

    # Transmit
    ap_eirp_2p4_dbm: float
    ap_eirp_5_dbm: float
    gw_eirp_5_dbm: float
    gw_antenna_gain_db: float                # applied at receiver in direct link

    # Propagation
    path_loss_exponent: float
    path_loss_ref_distance_m: float
    blocker_attenuation_db: float

    # Noise
    noise_figure_db: float

    # Rectenna
    rectenna_sensitivity_w: float
    rectenna_saturation_w: float
    rectenna_max_efficiency: float
    rectenna_linear_gain: float

    # Battery
    battery_capacity_j: float
    battery_cold_start_j: float
    battery_leakage_w: float

    @classmethod
    def from_open(cls, open_: dict) -> "PhysicsConfig":
        def need(k, typ=float):
            if k not in open_:
                raise KeyError(f"open['{k}'] missing; declare it in the profile yaml")
            v = open_[k]
            return typ(v)

        p = cls(
            panel_elements_x=int(need("panel_elements_x", int)),
            panel_elements_z=int(need("panel_elements_z", int)),
            panel_element_spacing_m=need("panel_element_spacing_m"),
            panel_reflection_coeff=need("panel_reflection_coeff"),
            panel_phase_alphabet=int(need("panel_phase_alphabet", int)),
            panel_codebook_size=int(need("panel_codebook_size", int)),
            carrier_2p4_ghz_hz=need("carrier_2p4_ghz_hz"),
            carrier_5_ghz_hz=need("carrier_5_ghz_hz"),
            bandwidth_2p4_hz=need("bandwidth_2p4_mhz") * 1e6,
            bandwidth_5_hz=need("bandwidth_5_mhz") * 1e6,
            ap_eirp_2p4_dbm=need("ap_eirp_2p4_dbm"),
            ap_eirp_5_dbm=need("ap_eirp_5_dbm"),
            gw_eirp_5_dbm=need("gw_eirp_5_dbm"),
            gw_antenna_gain_db=need("gw_antenna_gain_db"),
            path_loss_exponent=need("path_loss_exponent"),
            path_loss_ref_distance_m=need("path_loss_ref_distance_m"),
            blocker_attenuation_db=need("blocker_attenuation_db"),
            noise_figure_db=need("noise_figure_db"),
            rectenna_sensitivity_w=need("rectenna_sensitivity_w"),
            rectenna_saturation_w=need("rectenna_saturation_w"),
            rectenna_max_efficiency=need("rectenna_max_efficiency"),
            rectenna_linear_gain=need("rectenna_linear_gain"),
            battery_capacity_j=need("battery_capacity_j"),
            battery_cold_start_j=need("battery_cold_start_j"),
            battery_leakage_w=need("battery_leakage_w"),
        )
        cls._validate(p)
        return p

    @staticmethod
    def _validate(p: "PhysicsConfig") -> None:
        if p.panel_elements_x < 1 or p.panel_elements_z < 1:
            raise ValueError("panel element counts must be >= 1")
        if p.panel_element_spacing_m <= 0:
            raise ValueError("panel_element_spacing_m must be > 0")
        if not (0.0 < p.panel_reflection_coeff <= 1.0):
            raise ValueError("panel_reflection_coeff must be in (0, 1]")
        if p.panel_phase_alphabet not in (2, 4, 8):
            raise ValueError("panel_phase_alphabet must be 2, 4, or 8")
        m = int(round(math.sqrt(p.panel_codebook_size)))
        if m * m != p.panel_codebook_size:
            raise ValueError("panel_codebook_size must be a perfect square for the canonical grid")
        if p.battery_capacity_j <= 0:
            raise ValueError("battery_capacity_j must be > 0")
        if not (0.0 <= p.battery_cold_start_j < p.battery_capacity_j):
            raise ValueError("0 <= battery_cold_start_j < battery_capacity_j required")
        if p.rectenna_sensitivity_w <= 0 or p.rectenna_saturation_w <= 0:
            raise ValueError("rectenna sensitivity and saturation must be > 0")
        if not (0.0 < p.rectenna_max_efficiency <= 1.0):
            raise ValueError("rectenna_max_efficiency must be in (0, 1]")

    def wavelength_m(self, band: str) -> float:
        f = self.carrier_2p4_ghz_hz if band == "2.4GHz" else self.carrier_5_ghz_hz
        return SPEED_OF_LIGHT_M_S / f

    def bandwidth_hz(self, band: str) -> float:
        return self.bandwidth_2p4_hz if band == "2.4GHz" else self.bandwidth_5_hz

    def eirp_linear_w(self, band: str, source: str = "ap") -> float:
        dbm = (self.ap_eirp_2p4_dbm if band == "2.4GHz" else
               (self.gw_eirp_5_dbm if source == "gw" else self.ap_eirp_5_dbm))
        return 10.0 ** ((dbm - 30.0) / 10.0)