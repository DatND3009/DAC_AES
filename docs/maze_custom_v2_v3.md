# Maze custom v2 and v3

| Setting | Custom v1 | Custom v2 | Custom v3 |
| --- | --- | --- | --- |
| Hidden 1×1 targets | Start room and two adjacent rooms | Same three rooms | Two adjacent rooms only |
| Episode end | 1,000-step timeout | 1,000-step timeout | First rewarded target entry, no timeout |
| Door changes | A–B–A at 50k / 100k | Random abrupt at 30k / 60k / 90k / 120k | Same as v2 |
| Agents | SAC, DAC, DAC dynamic beta | Those three plus DAC dynamic alpha and DAC dynamic alpha+beta | Same five as v2 |
| Runs | 54 | 90 | 90 |

Each run uses 150,000 environment steps and seeds 42–47. The new campaigns
contain 180 runs: five agents × three modes × six seeds × two environments.
Custom v2 uses `maze_251`–`maze_340`; v3 uses `maze_341`–`maze_430`.
The active Kaggle notebook trains the new v3 campaign in 15 sessions of
six seeds. Each session covers one model/mode group; only session 1 is
enabled initially. The previous four-target v3 runs, artifacts, local
caches and reports were deleted before reusing `maze_341`–`maze_430`.
The new v3 is identified by `protocol_revision=2` in the environment,
manifest and per-run records. The v2 campaign is unchanged.

| Mode | Targets | Doors |
| --- | --- | --- |
| `steady` | Fixed for the whole run | Initial layout A |
| `drift_random` | Randomized each episode, fixed within the episode | Random abrupt changes |
| `drift_fixed` | Fixed for the whole run | Random abrupt changes |

The initial door layout is unchanged from v1. All four doors have width 10.
At each change, each door independently samples a new integer start uniformly
from the valid positions at least 15 cells away from its previous start.
Allowed starts are 3–35 in the lower/left half and 56–88 in the upper/right
half, inclusive. The displacement is therefore 15–32 cells and the old and
new openings do not overlap. The two wall axes use independent openings.
All four rooms remain connected. In v3 a door change can happen inside
an episode. The agent keeps its position if it remains free; if a closing
door covers it, it is placed at the nearest free cell center. Such a
projection is logged explicitly and does not award reward or end the
episode. Door changes never reset the agent to start by themselves.

Door RNG uses `(seed, phase, 1297)`, independently of targets, actions and
algorithm RNG. Identical seeds have identical door schedules across agents,
target modes and v2/v3. Targets use RNG `(seed, episode, 731)`.
V2 fixed targets are `(25,25)`, `(75,25)`, `(25,75)`.
V3 fixed targets are `(75,25)` in the right room and `(25,75)` in the
upper room. The start and diagonal rooms contain no targets in v3.

Actions 1–30,000 use the initial doors; actions 30,001–60,000 use the first
sampled layout, and so on. The observation remains raw `(x,y)`; targets
and door positions are not given to the policy.

V2 retains its 1,000-step episodes and +1 on every target re-entry, with
no termination on reward. V3 has no episode step limit. Entering either
target awards +1 and naturally terminates that episode. The training loop
then resets the agent to `(0.5,0.5)`. This terminal transition does not
bootstrap from the target state. Global steps, replay, optimizer state
and learned parameters persist; training stops at 150,000 global steps.
If no target is reached, the agent can continue for the entire run without
an episode reset.

In v3 `drift_random`, both targets are resampled after each rewarded
episode, then remain fixed until the next reward. In `steady` and
`drift_fixed`, both targets stay fixed for the full run, including resets.

| Agent | DAC mixture alpha | Entropy beta |
| --- | --- | --- |
| SAC v2 | Not applicable | Automatic |
| DAC | 0.5 | 1 |
| DAC dynamic beta | 0.5 | Automatic, initialized at 1 |
| DAC dynamic alpha | State-dependent, existing alpha network | 1 |
| DAC dynamic alpha+beta | State-dependent, existing alpha network | Automatic, initialized at 1 |

Dynamic alpha retains the existing control coefficient −4 and regularization
0.001. Dynamic-beta DAC variants retain target mixture entropy −2. No agent
loss or optimizer is changed by these environments.

Manifests: `experiments/maze_custom_v2.json` and `maze_custom_v3.json`.
Hydra configurations: `custom_v2` and `custom_v3`. For example:

```sh
python train.py --config-name custom_v2 mode=steady variant=sac seed=42 wandb_cfg.run_name=maze_251
```

Outputs and W&B groups use their own version names, such as
`results/maze_custom_v3/<mode>/<model>/seed_<seed>/` and
`maze_custom_v3_<mode>`. Each episode-start record includes the actual
targets and door intervals. Door changes inside v3 episodes are recorded
in `events.jsonl`, including any closing-door projection. Coverage and
snapshots support all five phases and persist across rewarded resets.

## Analysis figures

Run `python draft/draft1.py --no-show` to prepare the current custom v3
report only. The script requires its 90 completed runs and all six seeds
in every model/mode group. API keys already
configured in the draft scripts remain in use. `--offline` uses cached
histories; `--refresh` downloads them again.

Missing runs are listed with their W&B state or validation reason.
No partial-seed mean is substituted. Rerunning reuses histories already
downloaded. The older `--version v3` command remains accepted; v2 is no
longer processed by this script.

For v3 the analysis validates revision 2, two targets and absence of an
episode timeout, preventing the previous four-target setting from being
mixed into new statistics even though the run names are reused.

The v3 report exports four PNG figures:

- Reward, 5 model rows × 3 mode columns, with the number of positive-reward
  seeds out of six in each legend.
- Cumulative visited cells, in the same 5×3 layout.
- Within-phase visited cells, 5×2 for the drift modes, comparing all five
  phases at the same elapsed steps since their own start.
- Reward per 1,000 steps, in the same 5×2 phase comparison layout.

Every curve is a mean with ±1 sample SD across six seeds, including seeds
with zero reward. Main reward curves use `train/total_reward`, cumulative
across all rewarded episode resets within each 150k-step run;
phase reward rates use exact 1,000-step differences, which can decrease
after a change. Phase coverage includes revisits to cells explored before
the phase. The script compares observed curves without assigning an
automatic recovery label.

Reports are saved under
`reports/maze_custom_v3/reward_coverage/<UTC timestamp>/`.
Add `--tag <label>` to distinguish a report revision. Each
folder contains the figures, per-run and per-phase CSVs, mean/SD/variance
CSVs, a reading guide and `report.json` with the exact W&B IDs and source
hashes. Reruns create a new timestamped folder. Cache data is kept separately
in `results/wandb_cache/maze_custom_v3/`. Existing v2 reports and caches
remain separate and unchanged.

## Zero-reward heatmaps

`draft/draft.py` now generates one 5-model × 3-mode heatmap grid for the
current v3 at 150k steps. It checks all 90 finished runs and includes only
seeds whose final cumulative reward is exactly zero. A seed with even one
reward is excluded. The visit counts of all eligible seeds in each group
are summed cell by cell; no best seed is selected and the counts are not
averaged. Each panel states the number of included seeds out of six.

The script reads the compact visit trajectories from the run-owned W&B
artifacts, with an exact-150k histogram snapshot as a fallback. It checks
the current v3 revision, source run ID, total visits and final coverage.
Groups with no zero-reward seeds are explicitly labelled.

Run `python draft/draft.py --no-show` when ready. Figures, selected-run
lists and summed matrices are saved under
`reports/maze_custom_v3/zero_reward_heatmaps/<UTC timestamp>/`. Artifact
data is cached under `results/wandb_cache/maze_custom_v3/artifacts/<run ID>/`.
`--offline` needs both scalar and visit-data caches. `--refresh` refreshes
histories and selected artifacts. `--vmax` controls the common color scale
(default 10 pooled visits, with higher values saturated).

Because groups may include five or six seeds, compare their recorded seed
counts alongside raw pooled intensities. Cyan crosses mark common fixed
target cells in steady/drift_fixed; random target locations differ across
seeds. Existing baseline reports and caches remain unchanged, although
`draft.py` has been repurposed for these v3 heatmaps.

Existing baseline figures and custom-v1 trade-off results have been moved
out of `results/draft`. Their locations are listed in `reports/README.md`;
their original content is preserved and the figures were not regenerated.
Custom-v1 cached histories are under `results/wandb_cache/maze_custom_v1/`.
