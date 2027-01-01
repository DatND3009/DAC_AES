import math

import torch

from dac_aes.algorithms.dac import DACRefine, optimize_all, soft_update


class EntropyInspectionAgent(DACRefine):
    def __init__(self, config, device, actor_entropy, value_entropy,
                 mix_weight=0.5, temperature=1.0, ratio_epsilon=1e-6):
        """Select actor/value entropy formulas while retaining the DAC learning machinery."""
        super().__init__(config, device, mix_weight, temperature,
                         ratio_epsilon=ratio_epsilon)
        if actor_entropy not in ("dac", "policy") or value_entropy not in ("mixture", "policy"):
            raise ValueError("Unknown entropy intervention")
        self.actor_entropy = actor_entropy
        self.value_entropy = value_entropy
        self.gradient_metrics = {}

    def losses_for_batch(self, batch, capture=False):
        """Build Q, actor, V and R losses plus optional probes for the selected entropy intervention."""
        state, action, reward, next_state, done = batch
        with torch.no_grad():
            target = self.scaled_reward(reward) + (1 - done) * self.config.gamma * self.value_target(next_state)
        critic_loss = self.critic_loss(self.q1(state, action), self.q2(state, action), target)
        new_action, log_pi = self.actor.sample(state)
        ratio_pi = self.ratio_probability(state, new_action)
        ratio_replay = self.ratio_probability(state, action)
        log_ratio = ratio_pi.log()
        ratio_loss = -(self.rho * log_ratio + (1 - self.rho) * torch.log1p(-ratio_replay)).mean()
        q = torch.minimum(self.q1(state, new_action), self.q2(state, new_action))
        with torch.no_grad():
            replay_log_pi = self.actor.log_prob(state, action)
            policy_surprise = log_ratio - math.log(self.rho) - log_pi
            replay_surprise = ratio_replay.log() - math.log(self.rho) - replay_log_pi
            clipped_replay = replay_surprise.clamp(-self.action_dim, self.action_dim)
            mixture_entropy = self.rho * policy_surprise + (1 - self.rho) * clipped_replay
            policy_entropy = -log_pi.detach()
            selected_entropy = mixture_entropy if self.value_entropy == "mixture" else policy_entropy
            value_target = q + self.entropy_weight * selected_entropy
        value_loss = 0.5 * self._mse(self.value(state), value_target)
        coefficient = self.rho if self.actor_entropy == "dac" else 1.0
        actor_q = -q.mean()
        actor_pi = self.entropy_weight * coefficient * log_pi.mean()
        actor_ratio = -self.entropy_weight * self.rho * log_ratio.mean()
        actor_loss = (self.entropy_weight * self.rho * (log_pi - log_ratio) - q).mean() if self.actor_entropy == "dac" else (self.entropy_weight * log_pi - q).mean()
        if capture:
            self.update_probe = {name: tensor.detach().cpu().tolist() for name, tensor in {
                "state": state, "replay_action": action, "policy_action": new_action,
                "reward": reward, "next_state": next_state, "done": done,
                "policy_log_pi": log_pi, "replay_log_pi": replay_log_pi,
                "ratio_policy": ratio_pi, "ratio_replay": ratio_replay,
                "policy_surprise": policy_surprise, "replay_surprise_raw": replay_surprise,
                "replay_surprise_clipped": clipped_replay,
                "mixture_entropy": mixture_entropy, "policy_entropy": policy_entropy,
                "selected_value_entropy": selected_entropy, "q_policy": q,
                "value_target": value_target, "critic_target": target,
            }.items()}
        return {
            "critic_loss": critic_loss, "actor_loss": actor_loss,
            "value_loss": value_loss, "ratio_loss": ratio_loss,
            "actor_q": actor_q, "actor_pi": actor_pi, "actor_ratio": actor_ratio,
            "policy_entropy": policy_entropy.mean(), "mixture_entropy": mixture_entropy.mean(),
            "value_entropy": selected_entropy.mean(), "value_target": value_target.mean(),
            "q_target": target.mean(), "sampled_q": q.detach().mean(),
            "policy_surprise": policy_surprise.mean(), "replay_surprise_raw": replay_surprise.mean(),
            "replay_surprise_clipped": clipped_replay.mean(),
            "replay_clip_fraction": (replay_surprise != clipped_replay).double().mean(),
            "ratio_policy": ratio_pi.detach().mean(), "ratio_replay": ratio_replay.detach().mean(),
        }

    def measure_gradients(self, terms):
        """Measure actor Q, policy-entropy and ratio gradients without optimizer steps."""
        parameters = tuple(self.actor.parameters())
        gradients = {}
        for name in ("actor_q", "actor_pi", "actor_ratio"):
            grad = torch.autograd.grad(terms[name], parameters, retain_graph=True)
            gradients[name] = torch.cat([g.detach().reshape(-1).double() for g in grad])
        result = {f"gradient/{name}_norm": float(g.norm()) for name, g in gradients.items()}
        for first, second in (("actor_q", "actor_pi"), ("actor_q", "actor_ratio"), ("actor_pi", "actor_ratio")):
            a, b = gradients[first], gradients[second]
            denominator = a.norm() * b.norm()
            result[f"gradient/{first}_{second}_cosine"] = float(a.dot(b) / denominator) if denominator > 0 else None
        result["gradient/ratio_active_in_actor"] = self.actor_entropy == "dac"
        self.gradient_metrics = result

    def update(self, batch, step, inspect=False):
        """Update with replayed layouts and optionally retain gradient probes."""
        with self.actor.processor.context(batch[5].squeeze(-1).long()):
            terms = self.losses_for_batch(batch[:5], capture=inspect)
            if inspect:
                self.measure_gradients(terms)
            optimize_all([(self.q_opt, terms["critic_loss"]), (self.actor_opt, terms["actor_loss"]),
                          (self.value_opt, terms["value_loss"]), (self.ratio_opt, terms["ratio_loss"])])
        soft_update(self.value, self.value_target, self.config.tau)
        self.losses = {name: value.detach() for name, value in terms.items()}

    def metrics(self):
        """Return standard DAC metrics and the most recent gradient diagnostics."""
        return {**super().metrics(), **self.gradient_metrics}

    def checkpoint(self):
        """Export module and optimizer states for shared-warmup branch comparisons."""
        modules = ("actor", "q1", "q2", "value", "value_target", "ratio")
        optimizers = ("actor_opt", "q_opt", "value_opt", "ratio_opt")
        return {name: getattr(self, name).state_dict() for name in (*modules, *optimizers)}

    def restore(self, checkpoint):
        """Load module and optimizer states from a shared inspection checkpoint."""
        for name, state in checkpoint.items():
            getattr(self, name).load_state_dict(state)
