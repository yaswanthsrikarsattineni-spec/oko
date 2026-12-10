"""Training loop with atomic checkpoints, metric logging, per-episode seeds,
resume support, and unique run dirs."""
from __future__ import annotations
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .config import WardConfig
from .env import WardEnv, OBS_DIM
from .learning import MAPPOTrainer, MAPPOConfig, Rollout
from .checkpointing import (
    atomic_save, atomic_load, capture_rng, restore_rng, make_metadata,
)
from .logging_utils import RunLogger, gpu_memory_mb


@dataclass
class TrainProfile:
    name: str
    rollout_steps: int
    updates: int
    minibatch_size: int
    ppo_epochs: int
    seed: int
    out_dir: Path
    save_every: int = 1
    patient_whitelist: Optional[set[int]] = None


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_masks(info_batch: dict) -> dict:
    out = {}
    head_sizes = (4, 4, 16, 3)
    for a, info in info_batch.items():
        m = info["action_mask"]
        parts = {}
        idx = 0
        for i, d in enumerate(head_sizes):
            parts[i] = m[idx:idx + d]
            idx += d
        out[a] = parts
    return out


def _episode_seed(profile_seed: int, update_i: int) -> int:
    return profile_seed * 1_000_000 + update_i


def run_profile(cfg: WardConfig, profile: TrainProfile, device: str = "cpu",
                max_wall_seconds: Optional[float] = None,
                resume_from: Optional[Path] = None) -> dict:
    profile.out_dir = Path(profile.out_dir)
    profile.out_dir.mkdir(parents=True, exist_ok=True)

    if resume_from is not None:
        run_dir = Path(resume_from).parent
        if not run_dir.exists():
            raise FileNotFoundError(f"run dir for resume missing: {run_dir}")
        utc = run_dir.name.rsplit("_", 1)[-1] if "_" in run_dir.name else "resumed"
        resumed = True
    else:
        utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        run_dir = profile.out_dir / f"{profile.name}_seed{profile.seed}_{utc}"
        if run_dir.exists():
            raise FileExistsError(f"run dir exists, refusing to overwrite: {run_dir}")
        run_dir.mkdir(parents=True)
        resumed = False

    logger = RunLogger(run_dir)
    logger.set_summary("profile", profile.name)
    logger.set_summary("seed", profile.seed)
    logger.set_summary("config_hash", cfg.hash())
    logger.set_summary("resumed", resumed)
    if resume_from is not None:
        logger.set_summary("resume_from", str(resume_from))

    _seed_all(profile.seed)
    env = WardEnv(cfg, seed=profile.seed, patient_whitelist=profile.patient_whitelist)
    mp_cfg = MAPPOConfig()
    trainer = MAPPOTrainer(mp_cfg, device=device, seed=profile.seed)
    trainer.reset_hiddens()

    step_count = 0
    cumulative_reward = 0.0
    start_update_i = 0

    if resume_from is not None:
        ckpt = atomic_load(Path(resume_from))
        if ckpt["metadata"]["config_hash"] != cfg.hash():
            raise RuntimeError(
                f"resume config_hash mismatch: {ckpt['metadata']['config_hash']} vs {cfg.hash()}"
            )
        trainer.load_state_dict(ckpt["model"])
        restore_rng(ckpt["rng"])
        start_update_i = ckpt["progress"]["update_i"] + 1
        step_count = ckpt["progress"]["step_count"]
        cumulative_reward = ckpt["progress"]["cumulative_reward"]

    start_time = time.time()
    last_ckpt_path = resume_from

    for update_i in range(start_update_i, profile.updates):
        episode_seed = _episode_seed(profile.seed, update_i)
        _seed_all(episode_seed)
        obs, info = env.reset(seed=episode_seed)
        trainer.reset_hiddens()

        rollout = Rollout()
        for step_i in range(profile.rollout_steps):
            masks = _build_masks(info)
            masks_t = {a: {h: torch.as_tensor(masks[a][h], dtype=torch.bool, device=device).unsqueeze(0)
                           for h in masks[a]} for a in masks}
            actions, log_probs = trainer.act(obs, masks_t)
            values = trainer.value(obs)
            obs_next, rewards, terms, truncs, info_next = env.step(actions)
            done = terms["ap1"] or truncs["ap1"]
            rollout.obs.append(obs)
            rollout.actions.append(actions)
            rollout.log_probs.append(log_probs)
            rollout.rewards.append(rewards["ap1"])
            rollout.dones.append(done)
            rollout.values.append(values)
            rollout.masks.append({a: {h: masks[a][h] for h in masks[a]} for a in masks})
            obs, info = obs_next, info_next
            step_count += 1
            cumulative_reward += rewards["ap1"]
            if done:
                break

        result = trainer.update(rollout, minibatch_size=profile.minibatch_size,
                                epochs=profile.ppo_epochs)
        info_last = info["ap1"]
        logger.log_update({
            "update": update_i,
            "wall_s": round(time.time() - start_time, 2),
            "cumulative_reward": cumulative_reward,
            "alerts_total": info_last["alerts_total"],
            "alerts_served": info_last["alerts_total"] - info_last["alerts_missed"],
            "alerts_missed": info_last["alerts_missed"],
            "staleness_mean_us": info_last["staleness_mean_us"],
            "gpu_memory_mb": gpu_memory_mb(),
        })

        if (update_i + 1) % profile.save_every == 0 or update_i == profile.updates - 1:
            payload = {
                "metadata": make_metadata(cfg.hash(), profile.name,
                                          extra={"seed": profile.seed, "utc": utc}),
                "model": trainer.state_dict(),
                "rng": capture_rng(),
                "progress": {
                    "update_i": update_i,
                    "step_count": step_count,
                    "cumulative_reward": cumulative_reward,
                },
            }
            ckpt_path = run_dir / f"ckpt_update_{update_i + 1:05d}.pt"
            saved = atomic_save(payload, ckpt_path)
            last_ckpt_path = ckpt_path
            logger.set_summary("last_checkpoint", saved)

        if max_wall_seconds is not None and (time.time() - start_time) > max_wall_seconds:
            logger.set_summary("stopped_reason", "wall_clock_budget")
            break

    if last_ckpt_path is not None:
        logger.set_summary("final_checkpoint", str(last_ckpt_path))
    summary = logger.close()

    return {
        "profile": profile.name,
        "seed": profile.seed,
        "run_dir": str(run_dir),
        "update_count": profile.updates - start_update_i,
        "step_count": step_count,
        "cumulative_reward": cumulative_reward,
        "final_checkpoint": str(last_ckpt_path) if last_ckpt_path else None,
        "wall_seconds": summary["wall_seconds"],
        "resumed_from": str(resume_from) if resume_from else None,
    }


def run_full(cfg: WardConfig, full_profile: dict, splits: dict, device: str,
             out_root: Path, max_wall_seconds: Optional[float] = None,
             seeds: Optional[list[int]] = None) -> dict:
    if seeds is None:
        seeds = splits["seeds"]["train"]
    train_patients = set(splits["splits"][full_profile["split_key"]])
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    per_seed = []
    grand_start = time.time()
    for seed in seeds:
        elapsed = time.time() - grand_start
        remaining = None if max_wall_seconds is None else max(0.0, max_wall_seconds - elapsed)
        if remaining is not None and remaining <= 0:
            per_seed.append({"seed": seed, "status": "skipped_budget"})
            continue
        profile = TrainProfile(
            name=full_profile["name"],
            rollout_steps=full_profile["rollout_steps"],
            updates=full_profile["updates"],
            minibatch_size=full_profile["minibatch_size"],
            ppo_epochs=full_profile["ppo_epochs"],
            seed=seed,
            out_dir=out_root,
            save_every=full_profile.get("save_every", 10),
            patient_whitelist=train_patients,
        )
        print(f"[full] launching {profile.name} seed={seed} out={out_root}", flush=True)
        result = run_profile(cfg, profile, device=device, max_wall_seconds=remaining)
        print(f"[full] done seed={seed} run_dir={result['run_dir']} "
              f"wall={result['wall_seconds']}s", flush=True)
        per_seed.append({"seed": seed, "status": "complete", **result})

    summary = {
        "profile_name": full_profile["name"],
        "seeds": seeds,
        "train_patients": sorted(train_patients),
        "per_seed": per_seed,
        "grand_wall_seconds": round(time.time() - grand_start, 2),
    }
    (out_root / "full_run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary