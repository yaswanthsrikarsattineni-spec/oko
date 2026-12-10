"""Interface contract tests for the training loop.

These guard the return schema of run_profile, which the GPU smoke and the
readiness gate both depend on. Stage 6.5 added this file after a schema change
in Stage 6 broke gpu_smoke.py without any test noticing.
"""
from pathlib import Path

import pytest

from wardrl.config import WardConfig
from wardrl.train import TrainProfile, run_profile

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_KEYS = {
    "profile", "seed", "run_dir", "update_count", "step_count",
    "cumulative_reward", "final_checkpoint", "wall_seconds", "resumed_from",
}


@pytest.fixture(scope="module")
def cfg():
    return WardConfig.load(ROOT / "configs" / "synthetic_v0.yaml")


def test_run_profile_returns_required_schema(cfg, tmp_path):
    """run_profile must return exactly these keys; 'checkpoint' must NOT
    appear (it was renamed to 'final_checkpoint' in Stage 6)."""
    profile = TrainProfile(
        name="schema_guard",
        rollout_steps=4,
        updates=1,
        minibatch_size=2,
        ppo_epochs=1,
        seed=0,
        out_dir=tmp_path,
        save_every=1,
        patient_whitelist=None,
    )
    result = run_profile(cfg, profile, device="cpu")

    missing = REQUIRED_KEYS - set(result.keys())
    assert not missing, f"run_profile missing keys: {missing}; got {list(result.keys())}"
    assert "checkpoint" not in result, (
        "run_profile must not return legacy 'checkpoint' key; use 'final_checkpoint'"
    )

    assert result["final_checkpoint"] is not None
    assert Path(result["final_checkpoint"]).exists()
    assert result["update_count"] == 1
    assert result["step_count"] >= 1
    assert Path(result["run_dir"]).exists()


def test_run_profile_checkpoint_loadable(cfg, tmp_path):
    """The checkpoint returned by run_profile must be loadable via atomic_load
    and contain a 'model' key (not legacy 'state')."""
    from wardrl.checkpointing import atomic_load

    profile = TrainProfile(
        name="schema_guard2",
        rollout_steps=4,
        updates=1,
        minibatch_size=2,
        ppo_epochs=1,
        seed=0,
        out_dir=tmp_path,
        save_every=1,
        patient_whitelist=None,
    )
    result = run_profile(cfg, profile, device="cpu")
    ckpt = atomic_load(Path(result["final_checkpoint"]))
    assert "model" in ckpt, f"checkpoint payload missing 'model'; keys = {list(ckpt.keys())}"
    assert "metadata" in ckpt
    assert ckpt["metadata"]["config_hash"] == cfg.hash()
    assert "actor" in ckpt["model"]
    assert "critic" in ckpt["model"]