# Maze custom v2 and v3

| Setting | Custom v1 | Custom v2 | Custom v3 |
| --- | --- | --- | --- |
| Hidden 1×1 targets | Start room and two adjacent rooms | Same three rooms | All four rooms |
| Door changes | A–B–A at 50k / 100k | Random abrupt at 30k / 60k / 90k / 120k | Same as v2 |
| Agents | SAC, DAC, DAC dynamic beta | Those three plus DAC dynamic alpha and DAC dynamic alpha+beta | Same five as v2 |
| Runs | 54 | 90 | 90 |

Each run uses 150,000 environment steps and seeds 42–47. The new campaigns
contain 180 runs: five agents × three modes × six seeds × two environments.
Custom v2 uses `maze_251`–`maze_340`; v3 uses `maze_341`–`maze_430`.
The Kaggle notebook groups runs in sheet order into 20 sessions of nine runs.
Sessions 1–10 use v2; sessions 11–20 use v3. A session can span model or mode
boundaries. Only session 1 is enabled initially.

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
All four rooms remain connected.

Door RNG uses `(seed, phase, 1297)`, independently of targets, actions and
algorithm RNG. Identical seeds have identical door schedules across agents,
target modes and v2/v3. Targets retain v1's RNG `(seed, episode, 731)`;
v3 adds a fourth draw without changing the first three target positions.
Fixed targets are `(25,25)`, `(75,25)`, `(25,75)` and, in v3, `(75,75)`.

Actions 1–30,000 use the initial doors. After the normal episode reset at
30,000, actions 30,001–60,000 use the first sampled layout, and so on.
Episodes last 1,000 steps. The observation remains raw `(x,y)`; neither
targets nor door positions are given to the policy. Reward remains +1 upon
entering a target from a different cell, zero while staying inside, and +1
again after leaving and re-entering. There is no early termination for
reaching all targets. Replay and learned parameters persist through drift.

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
vertical and horizontal door intervals. Coverage and snapshots support
all five door phases.
