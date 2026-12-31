import json
import random
import sys
from contextlib import nullcontext
import hashlib
from pathlib import Path

import gymnasium
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .replay import ReplayBuffer
from .tracking import log_metrics, start_run, upload_and_prune
from .visits import record_visits
from .coverage import Coverage


def train(cfg, output):
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    with start_run(cfg) as run:
        if run is not None:
            run.define_metric("env_step")
            for prefix in ("train", "exploration", "aes"):
                run.define_metric(f"{prefix}/*", step_metric="env_step")
        train_environment(cfg, output, run)
        if run is not None:
            upload_and_prune(run, output, cfg.wandb_cfg)


def train_environment(cfg, output, run):
    tr = cfg.training
    if min(tr.total_steps, tr.buffer_size, tr.batch_size, tr.log_every) < 1:
        raise ValueError("Training steps, buffer, batch size and frequencies must be positive")
    if tr.learning_starts < 0:
        raise ValueError("learning_starts must be nonnegative")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if tr.cuda and torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(tr.cpu_threads)

    env = instantiate(cfg.env)
    state, reset_info = env.reset(seed=cfg.seed)
    env.action_space.seed(cfg.seed)
    if (not isinstance(env.observation_space, gymnasium.spaces.Box)
            or not isinstance(env.action_space, gymnasium.spaces.Box)
            or len(env.observation_space.shape) != 1 or len(env.action_space.shape) != 1):
        raise ValueError("Current agents require flat continuous observation/action spaces")
    observation_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
    if not (np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)):
        raise ValueError("Current policies require action bounds [-1, 1]; use an action-rescaling wrapper")
    agent_config = OmegaConf.merge(OmegaConf.to_container(tr, resolve=True),
                                  {"observation_dim": observation_dim, "action_dim": action_dim})
    agent_spec = OmegaConf.create(OmegaConf.to_container(cfg.variant.agent, resolve=True))
    agent_spec.config = agent_config
    agent = instantiate(agent_spec, device=device)
    if hasattr(agent, 'configure_environment'):
        agent.configure_environment(env)
    replay = ReplayBuffer(tr.buffer_size, cfg.seed, device, observation_dim, action_dim,
                          coordinate_dtype=getattr(env, 'coordinate_dtype', np.float32),
                          store_action_phase=hasattr(agent, 'set_action_phase') and hasattr(env, 'prepare_step'))
    coverage = Coverage(env, tr.total_steps)

    output.mkdir(parents=True, exist_ok=False)
    metadata = {"config": OmegaConf.to_container(cfg, resolve=True), "device": str(device),
                "python": sys.version.split()[0], "gymnasium": gymnasium.__version__,
                "torch": torch.__version__, "numpy": np.__version__,
                "layout": getattr(env, "layout", type(env).__name__), "observation_transform": "identity",
                "implementation": "pytorch_port",
                "observation_dim": observation_dim, "action_dim": action_dim,
                "critic_convention": "reward_divided_by_beta" if getattr(agent, "reward_normalized", False)
                                     else "beta_times_entropy",
                "source_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.rglob("*.py"))}}
    if coverage.enabled:
        metadata["visit_history"] = {"file": "visited_cells.npy", "grid_shape": list(coverage.shape),
                                     "encoding": "cell_id = y * width + x; one post-action visit per step"}
    if hasattr(agent, 'process_action'):
        metadata['action_processing'] = {
            'method': 'salpha_first_contact_backoff',
            'proposal': 'diagonal_gaussian',
            'log_prob': 'gaussian_interior_radial_face_integral_backoff_jacobian',
            'wall_backoff': env.wall_backoff,
            'wall_backoff_near_wall': 'half_remaining_normal_distance',
            'density_source': 'omron-sinicx/action-constrained-RL-benchmark@c6c09f8c22740c40b573f7e04afd37288cb0b31e',
            'density_function': 'alpha_distribution.radial_integral_gaussian',
            'action_bounds': [-1, 1],
            'replay_action': 'processed', 'loss_action': 'processed',
            'execution': 'processed_displacement_without_second_collision_projection',
            'coordinate_dtype': 'float64'}
        metadata['action_processing']['numerics_version'] = tr.action_processing_version
        metadata['action_processing']['replay_geometry'] = 'layout_at_collection' if env.door_drift else 'static'
    elif getattr(env,'layout',None)=='maze_custom_v6':
        metadata['action_processing']={
            'method':'tanh_legacy_gridmap','proposal':'diagonal_gaussian',
            'log_prob':'tanh_change_of_variables','replay_action':'tanh',
            'loss_action':'tanh','execution':'original_gridmap_try_move',
            'coordinate_dtype':'float64'}
    if run is not None:
        metadata["wandb_run_id"] = run.id
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{cfg.mode.name}/{cfg.variant.name}, seed={cfg.seed}, device={device}", flush=True)

    snapshots = set(tr.heatmap_steps) | set(coverage.phase_starts[1:]) | {tr.total_steps}
    total_reward = episode_reward = 0.0
    episode_length = completed_episodes = 0
    target_hits = np.zeros(len(getattr(env, "target_cells", [])), dtype=int)

    def write_episode(log, step, event, **values):
        log.write(json.dumps({"step": step, "event": event, **values}) + "\n")
        log.flush()

    with (
        (record_visits(output / "visited_cells.npy", tr.total_steps, coverage.shape)
         if coverage.enabled else nullcontext(None)) as visits,
        (output / "coverage.jsonl").open("w", encoding="utf-8") as log,
        (output / "episodes.jsonl").open("w", encoding="utf-8") as episode_log,
        (output / "events.jsonl").open("w", encoding="utf-8") as event_log,
    ):
        write_episode(episode_log, 0, "start", **reset_info)
        for step in range(1, tr.total_steps + 1):
            action_context = ()
            if hasattr(env, 'prepare_step'):
                state, phase = env.prepare_step()
                if hasattr(agent, 'set_action_phase'):
                    agent.set_action_phase(phase)
                    action_context = (phase,)
            # The upstream maze exposes raw (x, y); no extra rescaling is applied.
            action = env.action_space.sample() if step <= tr.learning_starts else agent.action(state)
            if step <= tr.learning_starts and hasattr(agent, 'process_action'):
                action = agent.process_action(state, action)
            next_state, reward, terminated, truncated, info = env.step(action)
            replay.add(state, action, reward, next_state, terminated, *action_context)

            cell = coverage.record(next_state, info, step)
            if visits is not None:
                visits[step - 1] = cell
            total_reward += reward
            episode_reward += reward
            episode_length += 1
            hit = info.get("target_hit", -1)
            if info.get("door_changed", False):
                event_log.write(json.dumps({"step": step, "event": "door_change", "phase": info["phase"],
                                            "door_openings": info["door_openings"],
                                            "door_projection": info.get("door_projection"),
                                            **info.get("door_change_details", {})}) + "\n")
            for event in info.get("events", ()):
                event_log.write(json.dumps({"step": step, **event}) + "\n")
            if hit >= 0:
                target_hits[hit] += 1
                event_log.write(json.dumps({"step": step, "event": "target_hit", "target": hit, "reward": reward}) + "\n")

            state = next_state
            if terminated or truncated:
                completed_episodes += 1
                write_episode(episode_log, step, "end", episode=completed_episodes - 1,
                              length=episode_length, episode_return=episode_reward,
                              unique_targets=info.get("unique_targets", 0))
                episode_reward = 0.0
                episode_length = 0
                if step < tr.total_steps:
                    state, reset_info = env.reset()
                    write_episode(episode_log, step, "start", **reset_info)
            if step > tr.learning_starts:
                agent.update(replay.sample(tr.batch_size), step - 1)
            if step % tr.log_every == 0 or step in snapshots:
                row = {"step": step, **coverage.metrics(info), "total_reward": total_reward,
                       "completed_episodes": completed_episodes, **agent.metrics()}
                row.update({f"target_{i}_hits": int(value) for i, value in enumerate(target_hits)})
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if visits is not None:
                    visits.flush()
                event_log.flush()
                log.flush()
                if run is not None:
                    log_metrics(run, row)
                print(f"step={step} cells={row.get('visited_cells', '-')} reward={total_reward:g} "
                      f"temperature={row['temperature']:.5g}", flush=True)
            if step in snapshots:
                coverage.snapshot(output / f"visits_{step:06d}.npz")

    summary = {"total_steps": tr.total_steps, "total_reward": total_reward,
               "completed_episodes": completed_episodes, "target_hits": target_hits.tolist(),
               **coverage.summary(tr.total_steps)}
    torch.save(agent.actor.state_dict(), output / "actor.pt")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    env.close()
    print(f"Results: {output}")


# Compatibility for callers of the earlier maze-only training entry point.
train_maze = train_environment
