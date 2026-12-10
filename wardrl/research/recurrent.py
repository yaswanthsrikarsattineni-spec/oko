"""Sequence PPO for redesigned runs. Historical trainer remains reproducible."""
import torch
from torch.nn import functional as F

from ..learning import MAPPOTrainer


class RecurrentPPO(MAPPOTrainer):
    @torch.no_grad()
    def act(self, obs_dict, masks_dict):
        return super().act(obs_dict, masks_dict)

    def sequence(self, rollout, agent, start, stop):
        # Recompute the prefix with current weights, truncate gradients at the
        # chunk boundary, and reset at each recorded episode termination.
        first = start
        while first and not rollout.dones[first-1]:
            first -= 1
        actor = self.actors[agent]
        hidden = None
        logps, entropy = [], []
        grad = torch.is_grad_enabled()
        for t in range(first, stop):
            if t and rollout.dones[t-1]:
                hidden = None
            obs = torch.as_tensor(rollout.obs[t][agent], device=self.device).reshape(1,-1)
            with torch.set_grad_enabled(grad and t >= start):
                if t < start:
                    _, hidden = actor(obs, hidden)
                    continue
                masks = {i:torch.as_tensor(m,device=self.device).reshape(1,-1)
                         for i,m in rollout.masks[t][agent].items()}
                actions = [torch.tensor([a],device=self.device) for a in rollout.actions[t][agent]]
                lp, ent, hidden = actor.evaluate(obs, actions, hidden, masks)
                logps.append(lp)
                entropy.append(ent)
        return torch.cat(logps), torch.cat(entropy)

    @torch.no_grad()
    def replay_error(self, rollout, chunk):
        maximum = 0.
        for start in range(0,len(rollout),chunk):
            stop = min(start+chunk,len(rollout))
            for agent in self.actors:
                lp,_ = self.sequence(rollout,agent,start,stop)
                old = lp.new_tensor([step[agent] for step in rollout.log_probs[start:stop]])
                maximum = max(maximum,(lp-old).abs().max().item())
        return maximum

    def update(self, rollout, minibatch_size=16, epochs=2, bootstrap=None):
        if not len(rollout):
            raise ValueError("empty rollout")
        if bootstrap is None and not rollout.dones[-1]:
            raise ValueError("unfinished rollout requires its bootstrap value")
        following = bootstrap or 0.
        gae = 0.
        advantages = []
        for rew, val, done in reversed(list(zip(rollout.rewards,rollout.values,rollout.dones))):
            gae = rew-val + (not done)*self.cfg.gamma*(following+self.cfg.lam*gae)
            advantages.append(gae)
            following = val
        adv = torch.tensor(advantages[::-1],device=self.device)
        returns = adv + adv.new_tensor(rollout.values)
        adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        chunks = list(range(0,len(rollout),minibatch_size))
        stats = []
        for _ in range(epochs):
            for index in torch.randperm(len(chunks)).tolist():
                start = chunks[index]
                stop = min(start+minibatch_size,len(rollout))
                batch = slice(start,stop)
                preds, policy, entropies, observations = [], [], [], []
                for agent in self.actors:
                    obs = torch.stack([torch.as_tensor(r[agent],device=self.device) for r in rollout.obs[batch]])
                    observations.append(obs)
                    if self.cfg.independent:
                        preds.append(self.critics[agent](obs))
                    lp, ent = self.sequence(rollout,agent,start,stop)
                    old = lp.new_tensor([r[agent] for r in rollout.log_probs[batch]])
                    ratio = (lp-old).exp()
                    clipped = ratio.clamp(1-self.cfg.clip_eps,1+self.cfg.clip_eps)
                    policy.append(-torch.minimum(ratio*adv[batch],clipped*adv[batch]).mean())
                    entropies.append(ent.mean())
                value = torch.stack(preds).mean(0) if preds else self.critic(torch.cat(observations,-1))
                critic = F.mse_loss(value,returns[batch])
                actor = torch.stack(policy).mean()-self.cfg.entropy_coef*torch.stack(entropies).mean()
                self.opt.zero_grad()
                (actor+self.cfg.value_coef*critic).backward()
                def norm(modules):
                    grads = [p.grad.norm() for m in set(modules.values()) for p in m.parameters()]
                    return torch.stack(grads).norm()
                ag,cg = norm(self.actors),norm(self.critics)
                row = torch.stack([actor.detach(),critic.detach(),ag,cg])
                if not row.isfinite().all():
                    raise FloatingPointError("nonfinite PPO update")
                torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]["params"],self.cfg.max_grad_norm,
                                               error_if_nonfinite=True)
                self.opt.step()
                stats.append(row)
        return dict(zip(("actor_loss","critic_loss","actor_grad","critic_grad"),
                        torch.stack(stats).mean(0).tolist()))
