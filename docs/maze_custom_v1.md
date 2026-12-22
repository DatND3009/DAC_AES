# Maze custom v1

![Maze, hidden targets and doorway phases](maze_custom_v1.png)

## Protocol

150,000 environment steps per run, 1,000 steps per episode, seeds 42–47.
Three agents: SAC v2, DAC (mixture alpha 0.5, beta 1), and DAC dynamic beta
(mixture alpha 0.5, initial beta 1, target mixture entropy -2).
The campaign contains 54 runs, grouped into nine sessions of six seeds.

The observation is only the raw position `(x, y)`. Target coordinates and door
phase are recorded for analysis and are never appended to the actor/critic input.
The start is `(0.5, 0.5)` in the lower-left room. No target is placed in the
upper-right room.

Each target occupies one half-open grid cell `[x,x+1) × [y,y+1)`.
Reward is **+1 on entry from a different cell**, zero while remaining in the
target cell, and +1 again after leaving and re-entering. There is no score cap
and no early termination after three points or after touching all targets.
Episodes reset at the time limit; timeout transitions still bootstrap.
Replay, networks, temperature learning, and the global interaction clock
continue across resets and door changes.

| Mode | Target locations | Doors |
| --- | --- | --- |
| `steady` | Fixed throughout the run | A throughout |
| `drift_random` | Resampled at each episode reset; fixed within that episode | A → B → A |
| `drift_fixed` | Fixed throughout the run | A → B → A |

Fixed target cells are `(25,25)`, `(75,25)`, `(25,75)`.
Random targets use integer local coordinates 5–42 inclusive, with an offset of
53 in x for the right room and in y for the upper room. Thus targets remain
inside their assigned rooms and away from walls in every door phase.
Their RNG uses `(seed, episode_index, 731)` independently of actions and
algorithm randomness. Models with the same seed therefore receive the same
random-target sequence at the same environment steps.

The five-cell-thick cross wall is inherited from the original DAC GridMap.
All four doorways have width 10. Phase A uses intervals `[15,25)` and `[75,85)`
along both wall axes. Phase B uses `[30,40)` and `[60,70)`.
The first 50k actions use A, the next 50k use B, and the last 50k use A again.
Changes happen at normal episode resets after steps 50,000 and 100,000.
All four rooms remain connected in every phase.

## Sessions

| Session | Mode | Model | Run names |
| --- | --- | --- | --- |
| 1 | steady | sac | maze_197–202 |
| 2 | steady | dac | maze_203–208 |
| 3 | steady | dac_dynamic_beta | maze_209–214 |
| 4 | drift_random | sac | maze_215–220 |
| 5 | drift_random | dac | maze_221–226 |
| 6 | drift_random | dac_dynamic_beta | maze_227–232 |
| 7 | drift_fixed | sac | maze_233–238 |
| 8 | drift_fixed | dac | maze_239–244 |
| 9 | drift_fixed | dac_dynamic_beta | maze_245–250 |

Every session uses seeds 42,43,44,45,46,47 in that order.
`experiments/maze_custom_v1.json` is the manifest shared by the notebook and
the new `Maze custom v1` spreadsheet tab. No campaign run is marked completed
merely because it is listed in the manifest.

## Critic conventions

DAC and DAC dynamic alpha use the reward-normalized convention of the paper:
`Q_target = reward / beta + gamma * V_target`,
`V_target = min_Q + mixture_entropy`,
and `actor_loss = alpha * (log_pi - log_ratio) - min_Q`.
For DAC in this campaign beta is exactly 1.

DAC dynamic beta and DAC dynamic alpha+beta keep reward unscaled and use beta
as the multiplier of mixture entropy in V/actor updates.
Their temperature loss is `log(beta) * (H_mix.detach() - H_target)`.
These two critic conventions are deliberately separate; changing beta in the
reward-normalized convention also changes the critic's reward units.

AES remains an environment-independent scheduler in `dac_aes/aes.py` and is
available through the existing `sac_aes` and `dac_aes` variants. It is not one
of the three agents in this campaign. Its EMA parameter named `beta` is distinct
from DAC's entropy temperature beta.

## Outputs and coverage

Outputs are separated by environment and mode:
`results/maze_custom_v1/<mode>/<model>/seed_<seed>/`.
W&B groups are `maze_custom_v1_<mode>`.

- `run.json`: resolved configuration, environment and agent dimensions, critic
  convention and source-file hashes.
- `visited_cells.npy`: uint16 cell IDs after each action, about 300 KB at 150k
  steps; reconstruct any prefix or time window with `dac_aes.visits.heatmap_at`.
- `episodes.jsonl`: episode starts with hidden target coordinates/door intervals,
  and episode ends with return and number of distinct targets reached.
- `events.jsonl`: exact steps and identities of rewarded target entries.
- `coverage.jsonl`: coverage and learning metrics, cumulative return and target hits.
- `visits_*.npz`: sparse compatibility snapshots; `summary.json` and `actor.pt`.

Coverage is computed from training trajectories. Episode resets do not count as
visits. All these files are included in the final W&B artifact.

To regenerate this illustration using the environment's actual grid:
`python scripts/plot_maze_custom_v1.py` (requires matplotlib).
