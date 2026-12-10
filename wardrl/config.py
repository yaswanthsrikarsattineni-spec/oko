from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import yaml

# USER-LOCKED BASELINE — these are the only source of truth for these fields.
LOCKED = {
    "ward_L_m": 20.0,
    "ward_W_m": 10.0,
    "ward_H_m": 3.5,
    "floor_area_m2": 200.0,
    "volume_m3": 700.0,
    "n_beds": 30,
    "n_patients": 30,
    "n_aps": 3,
    "n_agents": 3,
    "n_ris": 2,
    "n_streams": 120,
    "n_gateways": 30,
    "n_rectennas": 30,
    "n_sta": 30,
    "gateways_per_ap": 10,
    "streams_per_ap": 40,
    "streams_per_patient": 4,
}

# REFERENCE DESIGN placement (nominal simulation layout, not a surveyed floor plan).
PLACEMENT = {
    "bed_dx_m": 1.2,
    "bed_x0_m": 1.6,
    "bed_y0_m": 2.3,
    "bed_y1_m": 7.7,
    "bed_footprint_x_m": 0.9,
    "bed_footprint_y_m": 2.0,
    "gateway_z_m": 1.0,
    "aps": [[4.0, 5.0, 3.3], [10.0, 5.0, 3.3], [16.0, 5.0, 3.3]],
    "ris": [
        {"id": 1, "centre": [6.4, 0.0, 2.5], "normal": [0.0, 1.0, 0.0]},
        {"id": 2, "centre": [13.6, 10.0, 2.5], "normal": [0.0, -1.0, 0.0]},
    ],
}


def assert_locked() -> None:
    assert abs(LOCKED["ward_L_m"] * LOCKED["ward_W_m"] - LOCKED["floor_area_m2"]) < 1e-9
    assert abs(
        LOCKED["ward_L_m"] * LOCKED["ward_W_m"] * LOCKED["ward_H_m"] - LOCKED["volume_m3"]
    ) < 1e-9
    assert LOCKED["n_streams"] == LOCKED["streams_per_patient"] * LOCKED["n_patients"]
    assert LOCKED["n_beds"] == LOCKED["n_patients"]
    assert LOCKED["n_gateways"] == LOCKED["n_patients"]
    assert LOCKED["n_rectennas"] == LOCKED["n_patients"]
    assert LOCKED["n_sta"] == LOCKED["n_gateways"]
    assert LOCKED["gateways_per_ap"] * LOCKED["n_aps"] == LOCKED["n_gateways"]
    assert LOCKED["streams_per_ap"] * LOCKED["n_aps"] == LOCKED["n_streams"]
    assert LOCKED["n_agents"] == LOCKED["n_aps"]
    assert LOCKED["n_ris"] == 2


@dataclass(frozen=True)
class WardConfig:
    profile_name: str
    locked: dict
    placement: dict
    open: dict
    source_path: str

    @classmethod
    def load(cls, path) -> "WardConfig":
        assert_locked()
        p = Path(path).expanduser().resolve()
        with open(p, "r") as f:
            raw = yaml.safe_load(f) or {}
        profile_name = str(raw.get("profile_name", p.stem))

        user_locked = raw.get("locked") or {}
        for k, v in user_locked.items():
            if k in LOCKED and user_locked[k] != LOCKED[k]:
                raise ValueError(
                    f"locked baseline conflict: {k}={user_locked[k]!r} vs {LOCKED[k]!r}"
                )

        user_placement = raw.get("placement") or {}
        for k, v in user_placement.items():
            if k in PLACEMENT and user_placement[k] != PLACEMENT[k]:
                raise ValueError(
                    f"placement baseline conflict: {k} cannot differ from reference placement"
                )

        open_ = dict(raw.get("open") or {})
        cls._validate_panel_bounds(open_)

        return cls(
            profile_name=profile_name,
            locked=dict(LOCKED),
            placement={k: (list(v) if isinstance(v, list) else
                           [dict(r) for r in v] if isinstance(v, list) and v and isinstance(v[0], dict)
                           else v) for k, v in PLACEMENT.items()},
            open=open_,
            source_path=str(p),
        )

    @staticmethod
    def _validate_panel_bounds(open_: dict) -> None:
        W = float(open_.get("panel_width_m", 1.0))
        H = float(open_.get("panel_height_m", 1.0))
        if W <= 0 or H <= 0:
            raise ValueError("panel dimensions must be strictly positive")
        for ris in PLACEMENT["ris"]:
            cx, _cy, cz = ris["centre"]
            xs = [cx - W / 2, cx + W / 2]
            zs = [cz - H / 2, cz + H / 2]
            if min(xs) < 0.0 or max(xs) > LOCKED["ward_L_m"]:
                raise ValueError(f"RIS{ris['id']} exceeds ward length at width {W}")
            if min(zs) < 0.0 or max(zs) > LOCKED["ward_H_m"]:
                raise ValueError(f"RIS{ris['id']} exceeds ward height at height {H}")

    def canonical(self) -> dict:
        return {
            "profile_name": self.profile_name,
            "locked": self.locked,
            "placement": self.placement,
            "open": self.open,
        }

    def hash(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()