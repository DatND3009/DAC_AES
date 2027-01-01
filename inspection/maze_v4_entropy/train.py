import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from dac_aes.coverage import Coverage
from dac_aes.replay import ReplayBuffer
from dac_aes.tracking import ARTIFACT_TYPE, log_metrics, start_run, source_metadata
from dac_aes.visits import record_visits

from .agent import EntropyInspectionAgent
from .diagnostics import Diagnostics


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "configs/inspection/maze_v4_entropy/runs.yaml"


def source_hashes():
    """Hash the algorithm, inspection and plan files used by this branch."""
    paths = [*sorted((ROOT / "dac_aes").rglob("*.py")),
             *sorted(Path(__file__).parent.glob("*.py")), PLAN]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def experiment_setup(cfg):
    """Extract environment, training and seed fields for warmup compatibility checks."""
    resolved = OmegaConf.to_container(cfg, resolve=True)
    return {name: resolved[name] for name in ("env", "training", "seed")}


def load_config(branch, wandb_mode="disabled"):
    """Compose an entropy-ablation branch and attach its inspection settings."""
    plan = OmegaConf.load(PLAN)
    selected = plan.runs[branch]
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name=plan.config_name,
                      overrides=["variant=refine/dac", f"mode={plan.mode}", f"seed={plan.seed}"])
    for key in ("learning_starts", "batch_size", "buffer_size", "log_every"):
        cfg.training[key] = plan[key]
    cfg.training.total_steps = plan.steps
    cfg.training.heatmap_steps = plan.checkpoints
    cfg.variant.name = f"dac_entropy_{branch}"
    cfg.variant.agent._target_ = "inspection.maze_v4_entropy.agent.EntropyInspectionAgent"
    cfg.variant.agent.mix_weight = plan.alpha
    cfg.variant.agent.temperature = plan.beta
    OmegaConf.update(cfg, "variant.agent.actor_entropy", selected.actor_entropy, force_add=True)
    OmegaConf.update(cfg, "variant.agent.value_entropy", selected.value_entropy, force_add=True)
    cfg.wandb_cfg.mode = wandb_mode
    cfg.wandb_cfg.group = plan.protocol
    cfg.wandb_cfg.run_name = selected.run_id
    cfg.output_dir = f"results/{plan.protocol}"
    return cfg, plan


def make_agent(cfg, env):
    """Build the CUDA refined-DAC agent with the selected entropy terms."""
    training = OmegaConf.merge(OmegaConf.to_container(cfg.training, resolve=True),
                              {"observation_dim": 2, "action_dim": 2})
    agent = EntropyInspectionAgent(training, torch.device("cuda"),
                                  cfg.variant.agent.actor_entropy, cfg.variant.agent.value_entropy,
                                  mix_weight=cfg.variant.agent.mix_weight,
                                  temperature=cfg.variant.agent.temperature)
    agent.configure_environment(env)
    return agent


def make_replay(cfg, env):
    """Allocate a float64 replay buffer retaining collection-time phase IDs."""
    return ReplayBuffer(cfg.training.buffer_size, cfg.seed, torch.device("cuda"),
                        coordinate_dtype=env.coordinate_dtype, store_action_phase=True)


def rng_state():
    """Capture Python, NumPy, CPU and CUDA random-generator states."""
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    """Restore all random generators before continuing an inspection branch."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def transition(env, agent, replay, coverage, state, step, counters, events, episodes, warmup=False):
    """Collect and log one transition, handling reward and timeout resets."""
    state, phase = env.prepare_step()
    agent.set_action_phase(phase)
    action = agent.process_action(state, env.action_space.sample()) if warmup else agent.action(state)
    next_state, reward, terminated, truncated, info = env.step(action)
    replay.add(state, action, reward, next_state, terminated, phase)
    cell = coverage.record(next_state, info, step)
    counters["total_reward"] += reward
    counters["episode_reward"] += reward
    counters["episode_length"] += 1
    for event in info.get("events", ()):
        events.append({"step": step, **event})
    hit = info.get("target_hit", -1)
    if hit >= 0:
        counters["target_hits"][hit] += 1
        events.append({"step": step, "event": "target_hit", "target": hit, "reward": reward})
    if terminated or truncated:
        episodes.append({"step": step, "event": "end", "episode": counters["completed_episodes"],
                         "length": counters["episode_length"], "episode_return": counters["episode_reward"]})
        counters["completed_episodes"] += 1
        counters["episode_length"] = 0
        counters["episode_reward"] = 0.0
        if step < agent.config.total_steps:
            next_state, reset_info = env.reset()
            episodes.append({"step": step, "event": "start", **reset_info})
    return next_state, info, cell


def shared_warmup(cfg):
    """Collect one warmup trajectory and save identical initial states for all branches."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    env = instantiate(cfg.env)
    state, info = env.reset(seed=cfg.seed)
    env.action_space.seed(cfg.seed)
    agent = make_agent(cfg, env)
    replay, coverage = make_replay(cfg, env), Coverage(env, cfg.training.total_steps)
    events, episodes, visits = [], [{"step": 0, "event": "start", **info}], []
    counters = {"total_reward": 0.0, "episode_reward": 0.0, "episode_length": 0,
                "completed_episodes": 0, "target_hits": np.zeros(len(env.target_cells), dtype=int)}
    for step in range(1, cfg.training.learning_starts + 1):
        state, info, cell = transition(env, agent, replay, coverage, state, step, counters,
                                       events, episodes, warmup=True)
        visits.append(cell)
    checkpoint = copy.deepcopy(agent.checkpoint())
    arrays = [a[:replay.size].copy() for a in replay.arrays]
    signature = hashlib.sha256()
    for name in ("actor", "q1", "q2", "value", "value_target", "ratio"):
        for tensor in checkpoint[name].values():
            signature.update(tensor.detach().cpu().numpy().tobytes())
    for array in arrays:
        signature.update(array.tobytes())
    return {"agent": checkpoint, "env": env, "coverage": coverage, "state": state, "info": info,
            "arrays": arrays, "replay_rng": copy.deepcopy(replay.rng.bit_generator.state),
            "rng": rng_state(), "counters": counters, "events": events, "episodes": episodes,
            "visits": np.asarray(visits, dtype=np.uint16), "signature": signature.hexdigest(),
            "source_sha256": source_hashes(),
            "setup": experiment_setup(cfg)}


def write_row(stream, row):
    """Append one finite JSONL diagnostic record."""
    stream.write(json.dumps(row, allow_nan=False) + "\n")


def run_branch(branch, common, wandb_mode):
    """Restore shared warmup and train one branch with isolated diagnostics."""
    cfg, plan = load_config(branch, wandb_mode)
    output = ROOT / cfg.output_dir / cfg.wandb_cfg.run_name
    output.mkdir(parents=True, exist_ok=False)
    env = copy.deepcopy(common["env"])
    coverage = copy.deepcopy(common["coverage"])
    state, info = common["state"].copy(), copy.deepcopy(common["info"])
    counters = copy.deepcopy(common["counters"])
    replay = make_replay(cfg, env)
    replay.size = len(common["visits"])
    replay.position = replay.size % replay.capacity
    for destination, source in zip(replay.arrays, common["arrays"]):
        destination[:replay.size] = source
    replay.rng.bit_generator.state = copy.deepcopy(common["replay_rng"])
    agent = make_agent(cfg, env)
    agent.restore(copy.deepcopy(common["agent"]))
    inspector = Diagnostics(plan.diagnostics, agent)
    metadata = {"config": OmegaConf.to_container(cfg, resolve=True), "branch": branch,
                "inspection": OmegaConf.to_container(plan, resolve=True),
                "shared_warmup_sha256": common["signature"],
                "source_sha256": source_hashes(),
                "actor_policy_coefficient": .5 if agent.actor_entropy == "dac" else 1.0,
                "ratio_trained_in_all_branches": True, "torch": str(torch.__version__),
                "device": torch.cuda.get_device_name(), "diagnostics_rng": "separate_torch_generator",
                "mixture_value_estimator": "unchanged_DAC_replay_surprise_clamp_minus2_plus2",
                "diagnostic_timing": {"update_inspection": "before_optimizer_step",
                                      "action_inspection": "after_optimizer_step"},
                "visit_history": {"file": "visited_cells.npy", "grid_shape": list(coverage.shape),
                                  "encoding": "cell_id = y * width + x; post-action visit"}}
    try:
        with start_run(cfg) as run, \
                record_visits(output / "visited_cells.npy", cfg.training.total_steps, coverage.shape) as visits, \
                (output / "coverage.jsonl").open("w", encoding="utf-8") as metrics, \
                (output / "events.jsonl").open("w", encoding="utf-8") as event_log, \
                (output / "episodes.jsonl").open("w", encoding="utf-8") as episode_log, \
                (output / "update_inspection.jsonl").open("w", encoding="utf-8") as update_log, \
                (output / "action_inspection.jsonl").open("w", encoding="utf-8") as diagnostics:
            if run is not None:
                metadata["wandb_run_id"] = run.id
                run.define_metric("env_step")
                for prefix in ("train", "exploration", "inspection"):
                    run.define_metric(f"{prefix}/*", step_metric="env_step")
            metadata["source"] = source_metadata()
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            visits[:len(common["visits"])] = common["visits"]
            for row in common["events"]:
                write_row(event_log, row)
            for row in common["episodes"]:
                write_row(episode_log, row)
            row = {"step": cfg.training.learning_starts, **coverage.metrics(info),
                   "total_reward": counters["total_reward"], "completed_episodes": counters["completed_episodes"],
                   "temperature": agent.temperature}
            write_row(metrics, row)
            log_metrics(run, row)
            restore_rng(common["rng"])
            torch.save({"agent": common["agent"], "shared_warmup_sha256": common["signature"],
                        "state": state, "replay": common["arrays"], "replay_rng": common["replay_rng"],
                        "rng": common["rng"], "env": copy.deepcopy(env), "coverage": copy.deepcopy(coverage),
                        "counters": copy.deepcopy(counters), "diagnostics_rng": inspector.generator.get_state(),
                        "step": cfg.training.learning_starts},
                       output / "checkpoint_001000.pt")
            for step in range(cfg.training.learning_starts + 1, cfg.training.total_steps + 1):
                events, episodes = [], []
                state, info, cell = transition(env, agent, replay, coverage, state, step, counters, events, episodes)
                visits[step - 1] = cell
                for event in events:
                    write_row(event_log, event)
                for episode in episodes:
                    write_row(episode_log, episode)
                inspect = step % plan.diagnostics.every == 0
                agent.update(replay.sample(cfg.training.batch_size), step - 1, inspect=inspect)
                if inspect:
                    write_row(update_log, {"step": step, **agent.update_probe})
                    write_row(diagnostics, inspector.record(state, step, replay))
                if step % cfg.training.log_every == 0:
                    row = {"step": step, **coverage.metrics(info), "total_reward": counters["total_reward"],
                           "completed_episodes": counters["completed_episodes"], **agent.metrics()}
                    write_row(metrics, row)
                    for stream in (metrics, diagnostics, update_log, episode_log, event_log, visits):
                        stream.flush()
                    log_metrics(run, row)
                    print(f"{branch}: step={step} cells={row['visited_cells']} reward={counters['total_reward']:g}", flush=True)
                if step in plan.checkpoints:
                    coverage.snapshot(output / f"visits_{step:06d}.npz")
                    torch.save({"agent": copy.deepcopy(agent.checkpoint()), "state": state,
                                "replay": [a[:replay.size].copy() for a in replay.arrays],
                                "replay_rng": replay.rng.bit_generator.state, "rng": rng_state(),
                                "env": copy.deepcopy(env), "coverage": copy.deepcopy(coverage),
                                "counters": copy.deepcopy(counters),
                                "diagnostics_rng": inspector.generator.get_state(), "step": step},
                               output / f"checkpoint_{step:06d}.pt")
            torch.save(agent.actor.state_dict(), output / "actor.pt")
            summary = {"total_steps": cfg.training.total_steps, "total_reward": counters["total_reward"],
                       "completed_episodes": counters["completed_episodes"],
                       "target_hits": counters["target_hits"].tolist(), **coverage.summary(cfg.training.total_steps)}
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            if run is not None:
                import wandb
                artifact = wandb.Artifact(f"{run.id}-results", type=ARTIFACT_TYPE)
                artifact.add_dir(str(output))
                artifact.add_file(str(output.parent / "shared_warmup.pt"), name="shared_warmup.pt")
                logged = run.log_artifact(artifact, aliases=["latest"])
                if wandb_mode == "online":
                    logged.wait()
    finally:
        env.close()


def main():
    """Run selected ablation branches after preparing or loading their shared warmup."""
    parser = argparse.ArgumentParser(description="Four isolated entropy inspections, Maze v4 steady seed 43")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--branch", choices=list("ABCD"))
    parser.add_argument("--wandb", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--show-config", action="store_true")
    args = parser.parse_args()
    if args.show_config:
        print(OmegaConf.to_yaml(OmegaConf.load(PLAN)))
        return
    if not args.all and args.branch is None:
        parser.error("Select --all or --branch; no training is started without a selection")
    if not torch.cuda.is_available():
        raise RuntimeError("Entropy inspection requires CUDA; CPU training is disabled")
    cfg, plan = load_config("A", args.wandb)
    output = ROOT / cfg.output_dir
    branches = list(plan.runs) if args.all else [args.branch]
    for branch in branches:
        if (output / plan.runs[branch].run_id).exists():
            raise FileExistsError(output / plan.runs[branch].run_id)
    output.mkdir(parents=True, exist_ok=True)
    shared_path = output / "shared_warmup.pt"
    if shared_path.exists():
        common = torch.load(shared_path, weights_only=False)
        setup = experiment_setup(cfg)
        if common["source_sha256"] != source_hashes() or common["setup"] != setup:
            raise ValueError("Existing shared warm-up belongs to different source/settings; use a separate session directory")
    else:
        common = shared_warmup(cfg)
        torch.save(common, shared_path)
    try:
        for branch in branches:
            run_branch(branch, common, args.wandb)
    finally:
        common["env"].close()


if __name__ == "__main__":
    main()
