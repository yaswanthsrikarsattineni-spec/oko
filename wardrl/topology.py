from __future__ import annotations
import math
from dataclasses import dataclass
from .config import WardConfig, LOCKED, PLACEMENT


@dataclass(frozen=True)
class Patient:
    id: int
    row: int
    col: int
    bed_x: float
    bed_y: float
    gateway: tuple
    rectenna: tuple
    ap_id: int
    streams: tuple


@dataclass(frozen=True)
class AP:
    id: int
    position: tuple


@dataclass(frozen=True)
class RIS:
    id: int
    centre: tuple
    normal: tuple
    width: float
    height: float


def build(cfg: WardConfig) -> dict:
    patients = []
    for pid in range(1, LOCKED["n_patients"] + 1):
        r = (pid - 1) // 15
        c = (pid - 1) % 15
        bx = PLACEMENT["bed_x0_m"] + PLACEMENT["bed_dx_m"] * c
        by = PLACEMENT["bed_y0_m"] if r == 0 else PLACEMENT["bed_y1_m"]
        gw = (bx, by, PLACEMENT["gateway_z_m"])
        ap_id = 1 + math.floor(c / 5)
        streams = tuple((pid - 1) * 4 + k + 1 for k in range(4))
        patients.append(Patient(pid, r, c, bx, by, gw, gw, ap_id, streams))

    aps = [AP(i + 1, tuple(p)) for i, p in enumerate(PLACEMENT["aps"])]

    W = float(cfg.open.get("panel_width_m", 1.0))
    H = float(cfg.open.get("panel_height_m", 1.0))
    ris_list = [
        RIS(r["id"], tuple(r["centre"]), tuple(r["normal"]), W, H)
        for r in PLACEMENT["ris"]
    ]

    assoc = {ap.id: [] for ap in aps}
    for p in patients:
        assoc[p.ap_id].append(p.id)

    assert len(patients) == LOCKED["n_patients"], len(patients)
    assert len(aps) == LOCKED["n_aps"], len(aps)
    assert len(ris_list) == LOCKED["n_ris"], len(ris_list)
    for ap in aps:
        assert len(assoc[ap.id]) == LOCKED["gateways_per_ap"], (ap.id, len(assoc[ap.id]))
    assert sum(len(p.streams) for p in patients) == LOCKED["n_streams"]
    assert sum(len(v) for v in assoc.values()) == LOCKED["n_gateways"]

    return {"patients": patients, "aps": aps, "ris": ris_list, "association": assoc}


def writer_rotation(epoch: int) -> dict:
    """RIS1 <- AP[k+1], RIS2 <- AP[(k+1)%3+1]; k = epoch % 3."""
    k = epoch % 3
    return {1: k + 1, 2: ((k + 1) % 3) + 1}