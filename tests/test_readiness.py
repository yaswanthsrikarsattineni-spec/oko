import json
import shutil
import pytest
import torch
from pathlib import Path

from wardrl.config import WardConfig
from wardrl.train import TrainProfile
from wardrl.readiness import (
    verify_receipt, ReadinessError, ALLOWED_PROFILE_DIFFS,
    code_fingerprint,
)

ROOT = Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "outputs" / "smoke_gpu" / "smoke_report.json"


@pytest.fixture(scope="module")
def cfg():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0.yaml")


def _full_profile() -> TrainProfile:
    return TrainProfile(
        name="full_v1",
        rollout_steps=200,
        updates=500,
        minibatch_size=16,
        ppo_epochs=2,
        seed=10,
        out_dir=Path("outputs/runs/full_v1_seed10"),
        save_every=10,
        patient_whitelist=set(range(1, 19)),
    )


def _smoke_profile() -> TrainProfile:
    return TrainProfile(
        name="gpu_smoke",
        rollout_steps=64,
        updates=2,
        minibatch_size=16,
        ppo_epochs=2,
        seed=0,
        out_dir=Path("outputs/smoke_gpu"),
        save_every=1,
        patient_whitelist=None,
    )


def test_receipt_exists():
    assert RECEIPT.exists(), f"smoke receipt missing at {RECEIPT}"


def test_verify_passes_on_real_receipt(cfg):
    receipt = verify_receipt(cfg, RECEIPT, _full_profile(), _smoke_profile())
    assert receipt["checks"]["deterministic_replay"] is True
    assert receipt["config_hash"] == cfg.hash()


def test_fails_on_missing_receipt(cfg, tmp_path):
    with pytest.raises(ReadinessError):
        verify_receipt(cfg, tmp_path / "nonexistent.json",
                       _full_profile(), _smoke_profile())


def test_fails_on_config_hash_mismatch(cfg, tmp_path):
    data = json.loads(RECEIPT.read_text())
    data["config_hash"] = "0" * 64
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ReadinessError, match="config hash mismatch"):
        verify_receipt(cfg, p, _full_profile(), _smoke_profile())


def test_fails_on_false_mandatory_check(cfg, tmp_path):
    data = json.loads(RECEIPT.read_text())
    data["checks"]["deterministic_replay"] = False
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ReadinessError, match="mandatory checks not true"):
        verify_receipt(cfg, p, _full_profile(), _smoke_profile())


def test_fails_on_code_fingerprint_mismatch(cfg, tmp_path):
    data = json.loads(RECEIPT.read_text())
    data["code_fingerprint"]["torch"] = "0.0.0-wrong"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ReadinessError, match="code fingerprint mismatch"):
        verify_receipt(cfg, p, _full_profile(), _smoke_profile())


def test_fails_on_undeclared_profile_diff(cfg):
    """Changing minibatch_size is not allowed and must fail."""
    bad = _full_profile()
    bad = TrainProfile(
        name=bad.name, rollout_steps=bad.rollout_steps, updates=bad.updates,
        minibatch_size=64,   # <-- not in allowlist
        ppo_epochs=bad.ppo_epochs, seed=bad.seed, out_dir=bad.out_dir,
        save_every=bad.save_every, patient_whitelist=bad.patient_whitelist,
    )
    with pytest.raises(ReadinessError, match="undeclared profile"):
        verify_receipt(cfg, RECEIPT, bad, _smoke_profile())


def test_allowlist_contains_only_expected_fields():
    expected = {"rollout_steps", "updates", "seed", "out_dir", "save_every",
                "patient_whitelist", "name"}
    assert set(ALLOWED_PROFILE_DIFFS) == expected


def test_code_fingerprint_matches_environment():
    fp = code_fingerprint()
    assert fp["python"].startswith("3.11")
    assert fp["torch"] == torch.__version__
    assert fp["cuda_runtime"] == torch.version.cuda