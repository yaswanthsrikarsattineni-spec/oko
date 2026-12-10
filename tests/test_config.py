import pytest
import yaml
from wardrl.config import WardConfig, LOCKED, assert_locked


def test_locked_invariants_hold():
    assert_locked()


def test_floor_and_volume():
    assert LOCKED["ward_L_m"] * LOCKED["ward_W_m"] == 200.0
    assert LOCKED["ward_L_m"] * LOCKED["ward_W_m"] * LOCKED["ward_H_m"] == 700.0


def test_hash_is_stable_and_hex(cfg):
    assert cfg.hash() == cfg.hash()
    assert len(cfg.hash()) == 64
    int(cfg.hash(), 16)


def test_reject_locked_override(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"profile_name": "bad", "locked": {"n_patients": 29}, "open": {}}))
    with pytest.raises(ValueError):
        WardConfig.load(p)


def test_reject_placement_override(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"profile_name": "bad",
                                 "placement": {"bed_dx_m": 1.5}, "open": {}}))
    with pytest.raises(ValueError):
        WardConfig.load(p)


def test_reject_panel_too_tall(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"profile_name": "bad",
                                 "open": {"panel_height_m": 2.5}}))
    with pytest.raises(ValueError):
        WardConfig.load(p)