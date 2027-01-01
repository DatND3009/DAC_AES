import math

import torch


def values(tensor):
    """Convert detached tensors to JSON-safe lists without changing training tensors."""
    return tensor.detach().cpu().tolist()


class Diagnostics:
    def __init__(self, settings, agent):
        """Create an independent probe RNG and store anchor positions and sample count."""
        self.agent = agent
        self.settings = settings
        self.generator = torch.Generator(device=agent.device).manual_seed(int(settings.seed))
        self.anchors = torch.tensor(settings.anchor_states, dtype=torch.float64, device=agent.device)
        directions = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1],
                                   [1, 1], [-1, 1], [1, -1], [-1, -1]],
                                  dtype=torch.float64, device=agent.device)
        directions /= directions.norm(dim=1, keepdim=True)
        self.actions = torch.cat((directions * .25, directions * .85))

    def record(self, state, step, replay):
        """Measure policy, Q and ratio terms using the dedicated diagnostic generator."""
        agent, actor = self.agent, self.agent.actor
        current = torch.as_tensor(state, dtype=torch.float64, device=agent.device).reshape(1, 2)
        states = torch.cat((current, self.anchors))
        count = len(self.actions)
        batch = states.repeat_interleave(count, dim=0)
        proposals = self.actions.repeat(len(states), 1)
        with torch.no_grad():
            distribution = actor.distribution(batch)
            action = actor.process(batch, proposals)
            log_pi = actor._projected_log_prob(batch, action, distribution, proposals)
        action = action.detach().requires_grad_(True)
        q = torch.minimum(agent.q1(batch, action), agent.q2(batch, action))
        ratio = agent.ratio_probability(batch, action)
        q_gradient = torch.autograd.grad(q.sum(), action, retain_graph=True)[0]
        ratio_gradient = torch.autograd.grad(ratio.log().sum(), action)[0]
        pi_coefficient = agent.rho if agent.actor_entropy == "dac" else 1.0
        policy_bonus = -pi_coefficient * log_pi
        ratio_bonus = agent.rho * ratio.detach().log()
        active_ratio = ratio_bonus if agent.actor_entropy == "dac" else torch.zeros_like(ratio_bonus)
        score = q.detach() + policy_bonus + active_ratio
        samples = int(self.settings.samples_per_state)
        with torch.no_grad():
            repeated = states.repeat_interleave(samples, dim=0)
            sample_distribution = actor.distribution(repeated)
            noise = torch.randn(sample_distribution.loc.shape, generator=self.generator,
                                dtype=torch.float64, device=agent.device)
            raw = sample_distribution.loc + sample_distribution.scale * noise
            executed = actor.process(repeated, raw)
            sample_log_pi = actor._projected_log_prob(repeated, executed, sample_distribution, raw)
            policy_surprise = agent.log_ratio(repeated, executed) - math.log(agent.rho) - sample_log_pi
            q_samples = torch.minimum(agent.q1(repeated, executed), agent.q2(repeated, executed))
            sample_means = {"policy_entropy_mc": -sample_log_pi.reshape(len(states), samples).mean(1),
                            "mixture_policy_part_mc": agent.rho * policy_surprise.reshape(len(states), samples).mean(1),
                            "q_policy_mc": q_samples.reshape(len(states), samples).mean(1),
                            "expected_action_mc": executed.reshape(len(states), samples, 2).mean(1)}
            state_distribution = actor.distribution(states)
        result = []
        for index, position in enumerate(values(states)):
            selection = slice(index * count, (index + 1) * count)
            nearby = ((replay.arrays[0][:replay.size] - position) ** 2).sum(1) <= 1.0
            result.append({
                "kind": "current" if index == 0 else "anchor", "state": position,
                "mean": values(state_distribution.loc[index]), "std": values(state_distribution.scale[index]),
                "processed_actions": values(action[selection]), "log_pi": values(log_pi[selection, 0]),
                "q_min": values(q[selection, 0]), "ratio": values(ratio[selection, 0]),
                "q_action_gradient": values(q_gradient[selection]),
                "log_ratio_action_gradient": values(ratio_gradient[selection]),
                "actor_policy_bonus": values(policy_bonus[selection, 0]),
                "actor_ratio_bonus_raw": values(ratio_bonus[selection, 0]),
                "actor_score": values(score[selection, 0]),
                "nearby_replay_count": int(nearby.sum()),
                **{name: values(value[index]) for name, value in sample_means.items()},
            })
        return {"step": step, "actor_entropy": agent.actor_entropy,
                "value_entropy": agent.value_entropy, "probes": result}
