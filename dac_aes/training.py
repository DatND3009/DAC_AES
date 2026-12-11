import json
import random
import sys

import gymnasium
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .replay import ReplayBuffer
from .tracking import log_metrics, start_run, upload_and_prune


def train(cfg, output, run_id=None):
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    with start_run(cfg, run_id) as run:
        if run is not None:
            run.define_metric("env_step")
            for prefix in ("train", "exploration", "aes"):
                run.define_metric(f"{prefix}/*", step_metric="env_step")
        train_maze(cfg, output, run)
        if run is not None:
            upload_and_prune(run, output, cfg.wandb)


def train_maze(cfg, output, run):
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

    env = instantiate(cfg.env, door_drift=cfg.drift.enabled)
    state, _ = env.reset(seed=cfg.seed)
    env.action_space.seed(cfg.seed)
    size = env.observation_space.high
    agent = instantiate(cfg.variant.agent, device=device)
    replay = ReplayBuffer(tr.buffer_size, cfg.seed, device)

    output.mkdir(parents=True, exist_ok=False)
    metadata = {"config": OmegaConf.to_container(cfg, resolve=True), "device": str(device),
                "python": sys.version.split()[0], "gymnasium": gymnasium.__version__,
                "torch": torch.__version__, "numpy": np.__version__}
    if run is not None:
        metadata["wandb_run_id"] = run.id
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{cfg.drift.name}/{cfg.variant.name}, seed={cfg.seed}, device={device}", flush=True)

    phase_starts = [0]
    if cfg.drift.enabled:
        phase_starts.extend(s for s in env.drift_steps if s < tr.total_steps)
    counts = np.zeros((int(env.HEIGHT), int(env.WIDTH)), dtype=np.int64)
    phases = np.zeros((len(phase_starts), *counts.shape), dtype=np.int64)
    first_crossing = [None] * len(phase_starts)
    snapshots = set(tr.heatmap_steps) | set(phase_starts[1:]) | {tr.total_steps}

    with (output / "coverage.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, tr.total_steps + 1):
            # Network inputs use a fixed rescaling; coverage uses original coordinates.
            normalized = 2 * state / size - 1
            action = env.action_space.sample() if step <= tr.learning_starts else agent.action(normalized)
            next_state, reward, terminated, truncated, info = env.step(action)
            replay.add(normalized, action, reward, 2 * next_state / size - 1, terminated)

            phase = "ABC".index(info["door"])
            x, y = np.minimum(next_state.astype(int), size.astype(int) - 1)
            counts[y, x] += 1
            phases[phase, y, x] += 1
            if info["crossed_door"] and first_crossing[phase] is None:
                first_crossing[phase] = step - phase_starts[phase]

            state = env.reset()[0] if terminated or truncated else next_state
            if step > tr.learning_starts:
                # The SAC reference triggers its delayed actor by zero-based index.
                agent.update(replay.sample(tr.batch_size), step - 1)
            if step % tr.log_every == 0 or step in snapshots:
                row = {"step": step, "door": info["door"], "visited_cells": int(np.count_nonzero(counts)),
                       "phase_cells": int(np.count_nonzero(phases[phase])),
                       "first_crossing_steps": first_crossing[phase], **agent.metrics()}
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if run is not None:
                    log_metrics(run, row)
                print(f"step={step} door={row['door']} cells={row['visited_cells']} "
                      f"temperature={row['temperature']:.5g}", flush=True)
            if step in snapshots:
                np.savez_compressed(output / f"visits_{step:06d}.npz", cumulative=counts, per_phase=phases)

    summary = {"total_steps": tr.total_steps, "visited_cells": int(np.count_nonzero(counts)), "phases": []}
    for i, (start, stop) in enumerate(zip(phase_starts, phase_starts[1:] + [tr.total_steps])):
        summary["phases"].append({"door": "ABC"[i], "start": start, "stop": stop,
                                  "visited_cells": int(np.count_nonzero(phases[i])),
                                  "first_crossing_steps": first_crossing[i]})
    torch.save(agent.actor.state_dict(), output / "actor.pt")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    env.close()
    print(f"Results: {output}")
