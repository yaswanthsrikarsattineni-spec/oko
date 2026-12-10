"""Full-run readiness gate.

Reads the GPU smoke receipt and refuses to authorise training if the receipt
is missing, belongs to a different config or code state, has any mandatory
check false, or if the requested full profile differs from smoke in any field
outside the declared allowlist.
"""
from __future__ import annotations
import json
import platform
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from .config import WardConfig
from .env import OBS_DIM, ACTION_MASK_LEN, N_STREAMS, N_AGENTS
from .train import TrainProfile


MANDATORY_CHECKS = (
    "model_on_gpu",
    "weight_changed",
    "finite_loss",
    "nonzero_grad",
    "finite_grads",
    "resume_ok",
    "deterministic_replay",
)

# Fields allowed to differ between smoke and full profiles. Everything else
# must match exactly.
ALLOWED_PROFILE_DIFFS = frozenset({
    "rollout_steps",   # horizon
    "updates",         # horizon
    "seed",            # seeds
    "out_dir",         # path
    "save_every",      # checkpoint frequency
    "patient_whitelist",  # training split
    "name",            # per-seed label carries the seed
})


class ReadinessError(RuntimeError):
    pass


def code_fingerprint() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def _profile_field_diff(a: TrainProfile, b: TrainProfile) -> set[str]:
    diffs = set()
    for f in fields(TrainProfile):
        va = getattr(a, f.name)
        vb = getattr(b, f.name)
        # Sets compare by value; Path normalisation matters for out_dir
        if f.name == "out_dir":
            va, vb = Path(va), Path(vb)
        if va != vb:
            diffs.add(f.name)
    return diffs


def verify_receipt(
    cfg: WardConfig,
    receipt_path: Path,
    full_profile: TrainProfile,
    smoke_profile: TrainProfile,
) -> dict:
    """Return receipt on pass; raise ReadinessError on any fail."""
    receipt_path = Path(receipt_path)
    if not receipt_path.exists():
        raise ReadinessError(f"receipt not found: {receipt_path}")
    try:
        receipt = json.loads(receipt_path.read_text())
    except Exception as e:
        raise ReadinessError(f"receipt unreadable: {type(e).__name__}: {e}")

    # 1. Config hash
    if receipt.get("config_hash") != cfg.hash():
        raise ReadinessError(
            f"config hash mismatch: receipt {receipt.get('config_hash')!r} "
            f"vs current {cfg.hash()!r}"
        )

    # 2. Code fingerprint
    current = code_fingerprint()
    for k, v in receipt.get("code_fingerprint", {}).items():
        if current.get(k) != v:
            raise ReadinessError(f"code fingerprint mismatch on {k}: {v!r} vs {current.get(k)!r}")

    # 3. Mandatory checks
    checks = receipt.get("checks", {})
    failed = [k for k in MANDATORY_CHECKS if checks.get(k) is not True]
    if failed:
        raise ReadinessError(f"mandatory checks not true in receipt: {failed}")

    # 4. Topology conformance
    topo = checks.get("full_topology", {})
    expected = {
        "agents": N_AGENTS,
        "gateways": 30,
        "streams": N_STREAMS,
        "panels": 2,
        "obs_dim": OBS_DIM,
        "action_mask_len": ACTION_MASK_LEN,
    }
    for k, v in expected.items():
        if topo.get(k) != v:
            raise ReadinessError(
                f"topology mismatch on {k}: receipt {topo.get(k)!r} vs current {v!r}"
            )

    # 5. Profile diffs must be in the allowlist
    diffs = _profile_field_diff(full_profile, smoke_profile)
    undeclared = diffs - ALLOWED_PROFILE_DIFFS
    if undeclared:
        raise ReadinessError(
            f"undeclared profile differences: {sorted(undeclared)}. "
            f"Allowed differences: {sorted(ALLOWED_PROFILE_DIFFS)}"
        )

    return receipt


def preview(
    cfg: WardConfig,
    receipt_path: Path,
    full_profile: TrainProfile,
    smoke_profile: TrainProfile,
    splits: dict,
    out_root: Path,
) -> dict:
    """Verify and produce the launch plan without training."""
    receipt = verify_receipt(cfg, receipt_path, full_profile, smoke_profile)
    return {
        "status": "ready",
        "receipt_path": str(receipt_path),
        "config_hash": receipt["config_hash"],
        "gpu": receipt["gpu_identity"],
        "gpu_memory_gib": receipt["gpu_memory_gib"],
        "smoke_wall_seconds": receipt["train_result"]["wall_seconds"],
        "smoke_steps": receipt["train_result"]["step_count"],
        "full_profile": full_profile.name,
        "train_seeds": splits["seeds"]["train"],
        "train_patients": splits["splits"][splits["profiles"][full_profile.name]["split_key"]],
        "out_root": str(out_root),
        "estimated_wall_per_seed_s": round(
            (receipt["train_result"]["wall_seconds"] /
             max(receipt["train_result"]["step_count"], 1)) *
            full_profile.rollout_steps * full_profile.updates,
            1,
        ),
        "budget_wall_seconds": splits["profiles"][full_profile.name]["wall_clock_budget_s"],
    }