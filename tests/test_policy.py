import torch
import pytest
from wardrl.policy import Actor, Critic, masks_to_tensors
from wardrl.learning import MAPPOConfig, MAPPOTrainer, Rollout


def test_actor_forward_shapes():
    actor = Actor(obs_dim=89, action_dims=(4, 4, 16, 3), hidden=32)
    obs = torch.randn(5, 89)
    logits, h = actor(obs)
    assert h.shape == (5, 32)
    assert len(logits) == 4
    assert logits[0].shape == (5, 4)
    assert logits[1].shape == (5, 4)
    assert logits[2].shape == (5, 16)
    assert logits[3].shape == (5, 3)


def test_masked_head():
    actor = Actor(hidden=32)
    obs = torch.randn(2, 89)
    mask = {2: torch.tensor([[True] + [False] * 15, [True] + [False] * 15])}
    logits, _ = actor(obs, masks=mask)
    assert (logits[2][:, 1:] == float("-inf")).all()
    assert torch.isfinite(logits[2][:, 0]).all()


def test_sample_returns_valid_actions():
    actor = Actor(hidden=32)
    obs = torch.randn(1, 89)
    actions, lp, ent, _ = actor.sample(obs)
    assert len(actions) == 4
    assert actions[0].item() in range(4)
    assert actions[1].item() in range(4)
    assert actions[2].item() in range(16)
    assert actions[3].item() in range(3)
    assert torch.isfinite(lp).all()


def test_evaluate_matches_sample_log_prob():
    torch.manual_seed(0)
    actor = Actor(hidden=32)
    obs = torch.randn(1, 89)
    actions, lp_s, _, h = actor.sample(obs)
    lp_e, _, _ = actor.evaluate(obs, actions, None, None)
    assert torch.allclose(lp_s, lp_e, atol=1e-5)


def test_critic_shapes():
    c = Critic(n_agents=3, obs_dim=89, hidden=64)
    x = torch.randn(7, 3 * 89)
    v = c(x)
    assert v.shape == (7,)


def test_trainer_param_count_small():
    """4 GiB GPU constraint; parameter count must stay small."""
    t = MAPPOTrainer(MAPPOConfig(shared_actor=True), device="cpu")
    n = sum(p.numel() for p in t.actor.parameters()) + sum(p.numel() for p in t.critic.parameters())
    assert n < 50_000, f"model too large: {n} params"


def test_trainer_one_update_cpu():
    """CPU-only; verifies loss backward and weights change."""
    torch.manual_seed(0)
    t = MAPPOTrainer(MAPPOConfig(), device="cpu")
    before = [p.detach().clone() for p in t.actor.parameters()]

    rollout = Rollout()
    from wardrl.env import WardEnv
    from pathlib import Path
    cfg = __import__("wardrl.config", fromlist=["WardConfig"]).WardConfig.load(
        Path(__file__).resolve().parent.parent / "configs" / "synthetic_v0.yaml"
    )
    env = WardEnv(cfg, seed=0)
    obs, info = env.reset()
    t.reset_hiddens()
    for _ in range(16):
        from wardrl.train import _build_masks
        masks = _build_masks(info)
        mt = {a: {h: torch.as_tensor(masks[a][h]).unsqueeze(0) for h in masks[a]} for a in masks}
        actions, lp = t.act(obs, mt)
        v = t.value(obs)
        obs_n, r, term, trunc, info = env.step(actions)
        rollout.obs.append(obs)
        rollout.actions.append(actions)
        rollout.log_probs.append(lp)
        rollout.rewards.append(r["ap1"])
        rollout.dones.append(term["ap1"])
        rollout.values.append(v)
        rollout.masks.append(masks)
        obs = obs_n

    t.update(rollout, minibatch_size=8, epochs=1)
    after = [p.detach().clone() for p in t.actor.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after)), (
        "weights did not change after one update"
    )