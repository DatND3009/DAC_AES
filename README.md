# DAC_AES

Current experiment: **maze custom v1**, 3 hidden sparse targets in the start
room and its two neighboring rooms, with three target/door modes.

**54 runs = 3 agents × 3 modes × 6 paired seeds**, 150,000 steps per run.
Agents: SAC v2, DAC (alpha 0.5, beta 1), DAC dynamic beta (alpha 0.5).

![Maze custom v1](docs/maze_custom_v1.png)

## Run

```powershell
& ..\.venv\Scripts\python.exe train.py --config-name custom_v1 mode=steady variant=sac seed=42
& ..\.venv\Scripts\python.exe train.py --config-name custom_v1 mode=drift_random variant=dac seed=42
& ..\.venv\Scripts\python.exe train.py --config-name custom_v1 mode=drift_fixed variant=dac_dynamic_beta seed=42
```

Add `wandb_cfg.mode=disabled` for local-only output. Existing run directories
are not overwritten. Kaggle: use `kaggle/dac-aes.ipynb`, enabling exactly one
of nine sessions; each session runs six seeds sequentially. Run names are
maze_197–maze_250. The spreadsheet tab `Maze custom v1` and
`experiments/maze_custom_v1.json` list the same runs.

## Environment and rewards

- `steady`: fixed targets, fixed doors.
- `drift_random`: new hidden targets each episode, doors A→B→A at 50k/100k.
- `drift_fixed`: fixed targets throughout training, same door drift.

Reward is +1 when entering a target cell, 0 while staying, and +1 again on
re-entry. Episodes last 1,000 steps; reward does not end an episode.
The agent observes only `(x,y)`. See [the full protocol and session table](docs/maze_custom_v1.md).

## Project structure

- `dac_aes/environments/`: custom environments; `dac_aes/maze.py` retains
  the original DAC maze and legacy half-maze API.
- `configs/env/`: environment selection and parameters, independently of agents.
- `configs/mode/`: target resampling and door-drift combinations.
- `configs/variant/`: SAC/DAC variants. Actor, critics and replay infer flat
  observation/action dimensions from the environment. Policies currently require
  continuous actions in [-1,1]; other bounds need a rescaling wrapper.
- `dac_aes/aes.py`: reusable TD-proxy entropy scheduler.
- `dac_aes/coverage.py`: optional grid coverage diagnostics; the training loop
  also supports vector environments without a spatial grid.
- `dac_aes/visits.py`: reconstruct heatmaps from compact step-indexed visit histories.
- `scripts/prepare_custom_v1.py`: regenerate the paired run manifest and Kaggle sessions.

```python
from dac_aes.visits import heatmap_at
run_dir = "results/maze_custom_v1/drift_fixed/dac/seed_42"
heatmap = heatmap_at(run_dir, 123_456)
window = heatmap_at(run_dir, 80_000, start_step=50_000)
```

## Original baseline

The original reward-zero 300k-step experiment remains available with the
base config (`python train.py variant=dac drift=steady seed=42`). Its outputs
stay under `results/dac_four_rooms/`. The existing spreadsheet tab containing
180 baseline runs is preserved. See [the archived baseline notes](docs/baseline_maze.md).

## Verification

```powershell
& ..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Checks cover original GridMap behavior, hidden-target rewards and paired
resampling, doorway connectivity and phase boundaries, critic/temperature
losses, all nine campaign combinations, visit reconstruction, and notebook/manifest alignment.
