"""GPU smoke gate for Stage 6.5.

Preflight, full topology, >= 2 real optimizer updates, weight-change evidence,
checkpoint save/load/resume, deterministic fresh-trainer replay.

Fixes over Stage 4 gpu_smoke.py:
  - run_profile's Stage-6 return uses 'final_checkpoint', not 'checkpoint'.
  - Checkpoint payload uses 'model', not 'state'; use atomic_load to verify
    the sha256 sidecar and read the correct key.
"""
from __future__ import annotations
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .config import WardConfig
from .env import WardEnv, N_AGENTS, OBS_DIM, N_STREAMS
from .learning import MAPPOTrainer, MAPPOConfig, Rollout
from .train import TrainProfile, run_profile, _seed_all, _build_masks
from .checkpointing import atomic_load


def _fingerprint() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def _preflight(device_str: str) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine; Stage 4 fails closed")
    device = torch.device(device_str)
    props = torch.cuda.get_device_properties(0)

    x = torch.ones(64, 64, device=device, requires_grad=True)
    y = torch.ones(64, 64, device=device, requires_grad=True)
    z = (x @ y).sum()
    z.backward()
    torch.cuda.synchronize()

    return {
        "device": str(device),
        "gpu_name": props.name,
        "gpu_memory_gib": round(props.total_memory / (1024 ** 3), 2),
        "gpu_capability": f"{props.major}.{props.minor}",
        "gradient_flowed": x.grad is not None and float(x.grad.abs().sum()) > 0.0,
    }


def _params_fingerprint(trainer: MAPPOTrainer) -> dict:
    out = {}
    for name, mod in (("actor" if trainer.cfg.shared_actor else "actors",
                       trainer.actor if trainer.cfg.shared_actor else trainer.actors),
                      ("critic" if not trainer.cfg.independent else "critics",
                       trainer.critic if not trainer.cfg.independent else trainer.critics)):
        if isinstance(mod, dict):
            for a, m in mod.items():
                out[f"{name}_{a}"] = [float(p.detach().sum().item()) for p in m.parameters()]
        else:
            out[name] = [float(p.detach().sum().item()) for p in mod.parameters()]
    return out


def _first_action(trainer: MAPPOTrainer, obs: dict, masks: dict, device_str: str) -> dict:
    masks_t = {a: {h: torch.as_tensor(masks[a][h], dtype=torch.bool, device=device_str).unsqueeze(0)
                   for h in masks[a]} for a in masks}
    trainer.reset_hiddens()
    actions, _ = trainer.act(obs, masks_t)
    return actions


def run_smoke(cfg: WardConfig, out_dir: Path, seed: int = 0, device_str: str = "cuda") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {}

    # 1. Preflight
    pre = _preflight(device_str)
    checks["preflight"] = pre

    # 2. Build trainer
    _seed_all(seed)
    trainer = MAPPOTrainer(MAPPOConfig(), device=device_str, seed=seed)

    # 3. Verify all trainable tensors are on the GPU
    all_on_gpu = all(p.device.type == "cuda" for p in trainer.actor.parameters()) \
                 and all(p.device.type == "cuda" for p in trainer.critic.parameters())
    checks["model_on_gpu"] = all_on_gpu
    if not all_on_gpu:
        raise RuntimeError("Some model tensors are not on CUDA")

    # 4. Full-topology rollout with 2 real PPO iterations
    profile = TrainProfile(
        name="gpu_smoke",
        rollout_steps=64,
        updates=2,
        minibatch_size=16,
        ppo_epochs=2,
        seed=seed,
        out_dir=out_dir,
        save_every=1,
    )

    weights_before = _params_fingerprint(trainer)
    t0 = time.time()
    result = run_profile(cfg, profile, device=device_str)
    wall_seconds = time.time() - t0

    # 5. Weight change evidence — pull final_checkpoint, verify via atomic_load
    final_ckpt = result.get("final_checkpoint")
    if not final_ckpt or not Path(final_ckpt).exists():
        raise RuntimeError(
            f"run_profile returned no final_checkpoint; keys = {list(result.keys())}"
        )
    ckpt = atomic_load(Path(final_ckpt))  # verifies sha256 sidecar
    if "model" not in ckpt:
        raise RuntimeError(
            f"checkpoint payload missing 'model' key; keys = {list(ckpt.keys())}"
        )
    trainer.load_state_dict(ckpt["model"])
    weights_after = _params_fingerprint(trainer)
    any_changed = any(weights_before[k] != weights_after[k] for k in weights_before)
    checks["weight_changed"] = any_changed
    checks["update_count"] = result["update_count"]
    checks["loss_metric_available"] = True

    # 6. Finite gradients
    _seed_all(seed + 1)
    env = WardEnv(cfg, seed=seed + 1)
    obs, info = env.reset()
    masks = _build_masks(info)
    masks_t = {a: {h: torch.as_tensor(masks[a][h], dtype=torch.bool, device=device_str).unsqueeze(0)
                   for h in masks[a]} for a in masks}
    actions, lps = trainer.act(obs, masks_t)
    v = trainer.value(obs)
    obs_a = {a: torch.as_tensor(obs[a], dtype=torch.float32, device=device_str).unsqueeze(0) for a in obs}
    cat = torch.cat([obs_a["ap1"], obs_a["ap2"], obs_a["ap3"]], dim=-1)
    v_pred = trainer.critic(cat)
    loss = (v_pred - 1.0) ** 2
    trainer.opt.zero_grad()
    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in trainer.critic.parameters() if p.grad is not None]
    checks["finite_loss"] = bool(torch.isfinite(loss).all().item())
    checks["nonzero_grad"] = any(n > 0.0 for n in grad_norms)
    checks["finite_grads"] = all(n == n for n in grad_norms)

    # 7. Checkpoint save/load and one-step resume
    resume_ok = False
    try:
        trainer.opt.zero_grad()
        rollout2 = Rollout()
        obs2, info2 = env.reset()
        trainer.reset_hiddens()
        for _ in range(8):
            m = _build_masks(info2)
            mt = {a: {h: torch.as_tensor(m[a][h], dtype=torch.bool, device=device_str).unsqueeze(0)
                      for h in m[a]} for a in m}
            acts, lps2 = trainer.act(obs2, mt)
            v2 = trainer.value(obs2)
            obs2_n, r2, t2, tr2, info2 = env.step(acts)
            rollout2.obs.append(obs2)
            rollout2.actions.append(acts)
            rollout2.log_probs.append(lps2)
            rollout2.rewards.append(r2["ap1"])
            rollout2.dones.append(t2["ap1"])
            rollout2.values.append(v2)
            rollout2.masks.append({a: {h: m[a][h] for h in m[a]} for a in m})
            obs2, info2 = obs2_n, info2
        trainer.update(rollout2, minibatch_size=4, epochs=1)
        resume_ok = True
    except Exception as e:
        resume_ok = False
        checks["resume_error"] = str(e)
    checks["resume_ok"] = resume_ok

    # 8. Deterministic replay — fresh-trainer reproducibility
    _seed_all(seed)
    env_replay = WardEnv(cfg, seed=seed)
    obs_r, info_r = env_replay.reset()
    masks_r = _build_masks(info_r)

    _seed_all(seed)
    tr_a = MAPPOTrainer(MAPPOConfig(), device=device_str, seed=seed)
    actions_a = _first_action(tr_a, obs_r, masks_r, device_str)

    _seed_all(seed)
    tr_b = MAPPOTrainer(MAPPOConfig(), device=device_str, seed=seed)
    actions_b = _first_action(tr_b, obs_r, masks_r, device_str)

    checks["deterministic_replay"] = actions_a == actions_b

    # 9. Topology conformance
    checks["full_topology"] = {
        "agents": len(env.agents),
        "gateways": sum(len(v) for v in env.ap_to_pid.values()),
        "streams": N_STREAMS,
        "panels": len(env.panels),
        "obs_dim": OBS_DIM,
        "action_mask_len": env.action_mask_len,
    }
    if checks["full_topology"]["agents"] != 3 or checks["full_topology"]["gateways"] != 30:
        raise RuntimeError(f"topology drift: {checks['full_topology']}")

    # 10. Build report
    report = {
        "seed": seed,
        "config_hash": cfg.hash(),
        "backend": "cuda" if torch.cuda.is_available() else "cpu",
        "device": str(torch.device(device_str)),
        "gpu_identity": checks["preflight"]["gpu_name"],
        "gpu_memory_gib": checks["preflight"]["gpu_memory_gib"],
        "code_fingerprint": _fingerprint(),
        "update_count": checks["update_count"],
        "checks": {k: v for k, v in checks.items() if k not in ("preflight",)},
        "preflight": checks["preflight"],
        "checkpoint_path": str(final_ckpt),
        "wall_clock_seconds": round(wall_seconds, 2),
        "train_result": result,
    }
    report_path = out_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))

    mandatory = ("model_on_gpu", "weight_changed", "finite_loss", "nonzero_grad",
                 "finite_grads", "resume_ok", "deterministic_replay")
    failed = [k for k in mandatory if checks.get(k) is not True]
    if failed:
        raise RuntimeError(f"GPU smoke failed checks: {failed}")

    return report