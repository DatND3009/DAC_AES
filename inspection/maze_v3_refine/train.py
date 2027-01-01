import argparse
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

from .action_inspection import ActionInspection


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "configs" / "inspection" / "maze_v3_refine" / "runs.yaml"


def load_run(run_id, wandb_mode):
    """Compose a named inspection with its trace windows and reference run."""
    plan = OmegaConf.load(PLAN)
    run = plan.runs[run_id]
    profile = plan.profiles[run.profile]
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="custom_v3_refine",
                      overrides=[f"variant=refine/{run.model}", f"mode={run.mode}", f"seed={profile.seed}"])
    cfg.training.total_steps = profile.steps
    cfg.training.heatmap_steps = profile.snapshots
    cfg.wandb_cfg.mode = wandb_mode
    cfg.wandb_cfg.group = "maze_v3_refine_inspection"
    cfg.wandb_cfg.run_name = run_id
    cfg.output_dir = "results/maze_v3_refine_inspection"
    return cfg, profile.trace, run.reference


def write_row(stream, row):
    """Append one finite JSONL diagnostic record."""
    stream.write(json.dumps(row, allow_nan=False) + "\n")


def run_inspection(cfg, trace, reference, output, run):
    """Train one inspection while recording selected action probes and visit history."""
    training = cfg.training
    if not torch.cuda.is_available():
        raise RuntimeError("Maze v3 refine inspection requires CUDA, like the reference runs")
    device = torch.device("cuda")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True

    env = instantiate(cfg.env)
    try:
        _, reset_info = env.reset(seed=cfg.seed)
        env.action_space.seed(cfg.seed)
        agent_spec = OmegaConf.create(OmegaConf.to_container(cfg.variant.agent, resolve=True))
        agent_spec.config = OmegaConf.merge(OmegaConf.to_container(training, resolve=True), {
            "observation_dim": env.observation_space.shape[0],
            "action_dim": env.action_space.shape[0],
        })
        agent = instantiate(agent_spec, device=device)
        agent.configure_environment(env)
        replay = ReplayBuffer(training.buffer_size, cfg.seed, device, agent.observation_dim, agent.action_dim,
                              coordinate_dtype=env.coordinate_dtype, store_action_phase=True)
        coverage = Coverage(env, training.total_steps)
        inspector = ActionInspection(trace, agent, training)
        snapshots = set(training.heatmap_steps) | {training.total_steps} | set(coverage.phase_starts[1:])
        output.mkdir(parents=True, exist_ok=False)
        metadata = {
            "config": OmegaConf.to_container(cfg, resolve=True),
            "inspection": OmegaConf.to_container(trace, resolve=True),
            "reference_run": reference,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(device),
            "visit_history": {"file": "visited_cells.npy", "grid_shape": list(coverage.shape),
                              "encoding": "cell_id = y * width + x; one post-action visit per step"},
        }
        if run is not None:
            metadata["wandb_run_id"] = run.id
            run.define_metric("env_step")
            run.define_metric("train/*", step_metric="env_step")
            run.define_metric("exploration/*", step_metric="env_step")
        metadata["source"] = source_metadata()
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        total_reward = 0.0
        completed = 0
        target_hits = np.zeros(len(env.target_cells), dtype=int)
        episode_start = 0
        with (
            record_visits(output / "visited_cells.npy", training.total_steps, coverage.shape) as visits,
            (output / "coverage.jsonl").open("w", encoding="utf-8") as metrics,
            (output / "episodes.jsonl").open("w", encoding="utf-8") as episodes,
            (output / "events.jsonl").open("w", encoding="utf-8") as events,
            (output / "action_inspection.jsonl").open("w", encoding="utf-8") as diagnostics,
        ):
            write_row(episodes, {"step": 0, "event": "start", **reset_info})
            for step in range(1, training.total_steps + 1):
                state, phase = env.prepare_step()
                agent.set_action_phase(phase)
                inspection_row = None
                if step <= training.learning_starts:
                    action = agent.process_action(state, env.action_space.sample())
                elif inspector.active(step):
                    action, inspection_row = inspector.action(state, step, phase, replay)
                else:
                    action = agent.action(state)

                new_state, reward, terminated, truncated, info = env.step(action)
                if inspection_row is not None:
                    inspector.record(diagnostics, inspection_row, new_state, reward, terminated)
                replay.add(state, action, reward, new_state, terminated, phase)
                visits[step - 1] = coverage.record(new_state, info, step)
                total_reward += reward
                if info.get("door_changed", False):
                    write_row(events, {"step": step, "event": "door_change", "phase": phase,
                                       "door_openings": info["door_openings"],
                                       "door_projection": info.get("door_projection")})
                hit = info.get("target_hit", -1)
                if hit >= 0:
                    target_hits[hit] += 1
                    write_row(events, {"step": step, "event": "target_hit", "target": hit, "reward": reward})
                if terminated or truncated:
                    write_row(episodes, {"step": step, "event": "end", "episode": completed,
                                         "length": step - episode_start, "episode_return": reward,
                                         "unique_targets": info.get("unique_targets", 0)})
                    completed += 1
                    if step < training.total_steps:
                        _, reset_info = env.reset()
                        episode_start = step
                        write_row(episodes, {"step": step, "event": "start", **reset_info})
                if step > training.learning_starts:
                    agent.update(replay.sample(training.batch_size), step - 1)
                if step % training.log_every == 0 or step in snapshots:
                    row = {"step": step, **coverage.metrics(info), "total_reward": total_reward,
                           "completed_episodes": completed, **agent.metrics()}
                    row.update({f"target_{i}_hits": int(count) for i, count in enumerate(target_hits)})
                    write_row(metrics, row)
                    for stream in (metrics, episodes, events, diagnostics, visits):
                        stream.flush()
                    log_metrics(run, row)
                    print(f"step={step} cells={row['visited_cells']} reward={total_reward:g}", flush=True)
                if step in snapshots:
                    coverage.snapshot(output / f"visits_{step:06d}.npz")

        summary = {"total_steps": training.total_steps, "total_reward": total_reward,
                   "completed_episodes": completed, "target_hits": target_hits.tolist(),
                   **coverage.summary(training.total_steps)}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        torch.save(agent.actor.state_dict(), output / "actor.pt")
    finally:
        env.close()


def main():
    """Run one named inspection with the requested W&B mode."""
    parser = argparse.ArgumentParser(description="Run one Maze v3 refine inspection session")
    parser.add_argument("run_id", choices=list(OmegaConf.load(PLAN).runs))
    parser.add_argument("--wandb", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--show-config", action="store_true", help="Print the selected settings without training")
    args = parser.parse_args()
    cfg, trace, reference = load_run(args.run_id, args.wandb)
    if args.show_config:
        print(OmegaConf.to_yaml(OmegaConf.create({"config": cfg, "inspection": trace,
                                                  "reference_run": reference}), resolve=True))
        return
    output = ROOT / cfg.output_dir / args.run_id
    if output.exists():
        raise FileExistsError(f"Inspection directory already exists: {output}")
    with start_run(cfg) as run:
        run_inspection(cfg, trace, reference, output, run)
        if run is not None:
            import wandb

            artifact = wandb.Artifact(f"{run.id}-results", type=ARTIFACT_TYPE)
            artifact.add_dir(str(output))
            logged = run.log_artifact(artifact, aliases=["latest"])
            if args.wandb == "online":
                logged.wait()
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
