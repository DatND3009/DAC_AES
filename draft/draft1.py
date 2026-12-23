import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

if __package__:
    from . import draft
else:
    import draft


STEP = draft.STEP
OUTPUT_DIR = draft.DATA_DIR / "tradeoff"
COLORS = {"sac": "#2474b5", "dac": "#e78122", "dac_dynamic_beta": "#9467bd"}
FIELDS = {"coverage": "exploration/visited_cells", "reward": "train/total_reward",
          "temperature": "train/temperature", "policy_entropy": "train/policy_entropy",
          "mixture_entropy": "train/mixture_entropy",
          **{f"target_{i}_hits": f"train/target_{i}_hits" for i in range(3)}}


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def load_histories(specs, refresh=False, offline=False):
    documents = {}
    for spec in specs:
        if refresh or draft.cached_candidate(spec) is None:
            continue
        path = draft.DATA_DIR / "cache" / f"{spec['run_id']}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        # A coverage-only cache cannot establish that reward was zero.
        end = next((r for r in data["history"] if r["step"] == STEP), {})
        if finite(end.get("reward")) and end["reward"] >= 0:
            documents[spec["run_id"]] = data

    missing = {s["run_id"]: s for s in specs if s["run_id"] not in documents}
    if missing and not offline:
        api = draft.get_api()
        runs = api.runs(draft.PROJECT,
                       filters={"displayName": {"$in": list(missing)}, "state": "finished"},
                       order="-created_at", per_page=60)
        for run in runs:
            spec = missing.get(run.name)
            if spec is None or run.name in documents:
                continue
            group = f"maze_custom_v1_{spec['mode']}"
            config = run.config
            if (run.group != group or config.get("seed") != spec["seed"]
                    or config.get("training", {}).get("total_steps") != STEP
                    or config.get("variant", {}).get("name") != spec["model"]
                    or config.get("mode", {}).get("name") != spec["mode"]):
                continue
            records = {}
            # Reading all rows avoids dropping early rows with missing entropy fields.
            for row in run.scan_history(page_size=1000, use_cache=False):
                raw_step = row.get("env_step")
                if not finite(raw_step) or not float(raw_step).is_integer() or not 0 <= raw_step <= STEP:
                    continue
                step = int(raw_step)
                values = records.setdefault(step, {"step": step})
                for local, remote in FIELDS.items():
                    if finite(row.get(remote)):
                        values[local] = float(row[remote])
            end = records.get(STEP, {})
            if draft.coverage_value(end.get("coverage")) is None or not finite(end.get("reward")):
                continue
            data = {"version": 2, "base_url": draft.BASE_URL, "project": draft.PROJECT,
                    **spec, "run_name": spec["run_id"], "wandb_id": run.id,
                    "group": group, "state": "finished", "required_steps": STEP,
                    "history": [records[s] for s in sorted(records) if "coverage" in records[s]]}
            path = draft.DATA_DIR / "cache" / f"{run.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            documents[run.name] = data
            print(f"Downloaded {run.name}: coverage={end['coverage']:g}, reward={end['reward']:g}", flush=True)
    absent = [s["run_id"] for s in specs if s["run_id"] not in documents]
    if absent:
        raise RuntimeError("Missing complete coverage+reward histories: " + ", ".join(absent)
                           + ". No missing reward is treated as zero. Remove --offline to download.")
    return documents


def average_ranks(values):
    """Average ranks for ties; no scipy dependency."""
    _, inverse, counts = np.unique(np.asarray(values), return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return ((last - counts + 1 + last) / 2)[inverse]


def spearman(rows):
    if len(rows) < 3:
        return None
    x = average_ranks([r["reward"] for r in rows])
    y = average_ranks([r["coverage"] for r in rows])
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def make_records(documents, window_size):
    runs, windows = [], []
    for data in documents.values():
        index = {r["step"]: r for r in data["history"]}
        end = index[STEP]
        if (draft.coverage_value(end.get("coverage")) is None or not finite(end.get("reward"))
                or end["reward"] < 0):
            raise ValueError(f"Invalid final metrics: {data['run_name']}")
        base = {"run_name": data["run_name"], "mode": data["mode"],
                "model": data["model"], "seed": data["seed"]}
        record = {**base, **{k: end[k] for k in FIELDS if k in end},
                  "received_reward": end["reward"] > 0}
        previous_step = 0
        record["first_reward_interval_start"] = None
        record["first_reward_interval_end"] = None
        for step in sorted(index):
            reward = index[step].get("reward")
            if not finite(reward):
                continue
            if reward > 0:
                record["first_reward_interval_start"] = previous_step
                record["first_reward_interval_end"] = step
                break
            previous_step = step
        hits = [end.get(f"target_{i}_hits") for i in range(3)]
        if all(finite(v) for v in hits):
            if sum(hits) != end["reward"]:
                raise ValueError(f"Target-hit total disagrees with reward: {data['run_name']}")
            record["distinct_targets_hit"] = sum(v > 0 for v in hits)
            record["dominant_target"] = int(np.argmax(hits)) if sum(hits) else None
            record["dominant_target_reward_share"] = max(hits) / sum(hits) if sum(hits) else None
        runs.append(record)

        # Known initial counters are zero. Other missing boundaries are not interpolated.
        index[0] = {"coverage": 0, "reward": 0}
        for start in range(0, STEP, window_size):
            stop = start + window_size
            if start not in index or stop not in index:
                continue
            a, b = index[start], index[stop]
            if not all(finite(r.get(k)) for r in (a, b) for k in ("coverage", "reward")):
                continue
            new_cells, reward_gain = b["coverage"] - a["coverage"], b["reward"] - a["reward"]
            if new_cells < 0 or reward_gain < 0:
                raise ValueError(f"Cumulative counters decreased: {data['run_name']}")
            windows.append({**base, "start_step": start, "stop_step": stop,
                            "new_cells": new_cells, "reward_gain": reward_gain,
                            **{k: b[k] for k in ("temperature", "policy_entropy", "mixture_entropy") if k in b}})
    return runs, windows


def summarize(runs, low_reward):
    summaries = []
    for mode in draft.MODES:
        for model in draft.MODELS:
            group = [r for r in runs if r["mode"] == mode and r["model"] == model]
            reward = np.array([r["reward"] for r in group])
            coverage = np.array([r["coverage"] for r in group])
            total = reward.sum()
            row = {"mode": mode, "model": model, "n_runs": len(group),
                   "zero_reward_runs": int((reward == 0).sum()),
                   "positive_reward_runs": int((reward > 0).sum()),
                   "reward_1_to_threshold_runs": int(((reward > 0) & (reward <= low_reward)).sum()),
                   "reward_above_threshold_runs": int((reward > low_reward).sum()),
                   "low_reward_threshold": low_reward,
                   "reward_mean": float(reward.mean()), "reward_median": float(np.median(reward)),
                   "reward_max": float(reward.max()), "coverage_mean": float(coverage.mean()),
                   "coverage_std": float(coverage.std(ddof=0)),
                   "top_one_reward_share": float(reward.max() / total) if total else None,
                   "top_two_reward_share": float(np.sort(reward)[-2:].sum() / total) if total else None,
                   "spearman_reward_coverage": spearman(group)}
            for label, mask in (("zero", reward == 0), ("positive", reward > 0)):
                row[f"coverage_{label}_reward_mean"] = float(coverage[mask].mean()) if mask.any() else None
            summaries.append(row)
    return summaries


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(runs, windows, low_reward, window_size, no_show):
    import matplotlib
    if no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for col, mode in enumerate(draft.MODES):
        top, bottom = axes[:, col]
        for model in draft.MODELS:
            group = [r for r in runs if r["mode"] == mode and r["model"] == model]
            period = [r for r in windows if r["mode"] == mode and r["model"] == model]
            color = COLORS[model]
            top.scatter([r["reward"] for r in group], [r["coverage"] for r in group],
                        color=color, s=48, alpha=.85, label=f"{draft.LABELS[model]} (n={len(group)})")
            bottom.scatter([r["reward_gain"] for r in period], [r["new_cells"] for r in period],
                           color=color, s=16, alpha=.4)
        # Label only the two largest reward outliers to keep points readable.
        outliers = sorted([r for r in runs if r["mode"] == mode], key=lambda r: r["reward"], reverse=True)[:2]
        for r in outliers:
            top.annotate(r["run_name"], (r["reward"], r["coverage"]), xytext=(4, 6),
                         textcoords="offset points", fontsize=7)
        top.set(title=f"{mode}: final run metrics", xlabel="Total reward at 150k", ylabel="Cumulative visited cells")
        bottom.set(title=f"{mode}: {window_size:,}-step windows", xlabel="Reward gained in window",
                   ylabel="New global cells discovered in window")
        for ax in (top, bottom):
            ax.set_xscale("symlog", linthresh=max(1, low_reward))
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
        top.legend(fontsize=7)
    fig.suptitle("Reward versus exploration: individual seeds and time windows", fontsize=14)
    fig.savefig(OUTPUT_DIR / "tradeoff.png", dpi=160)
    if not no_show:
        plt.show()
    plt.close(fig)


def write_report(runs, windows, summaries, low_reward, window_size):
    fmt = lambda x: "undefined" if x is None else f"{x:.2f}"
    lines = ["# Reward / coverage trade-off at 150k", "",
             f"All {len(runs)} finished runs are included. Zero reward means exactly 0; the low-positive bin is 1–{low_reward:g}.",
             "Missing reward is never counted as zero. The positive bin is descriptive, not a success criterion.", "",
             "| Mode | Model | Zero | Positive | Low positive | Above threshold | Reward mean / median | Coverage mean ± SD | Spearman rho |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['mode']} | {s['model']} | {s['zero_reward_runs']}/{s['n_runs']} | "
                     f"{s['positive_reward_runs']}/{s['n_runs']} | {s['reward_1_to_threshold_runs']} | "
                     f"{s['reward_above_threshold_runs']} | {s['reward_mean']:.2f} / {s['reward_median']:.2f} | "
                     f"{s['coverage_mean']:.1f} ± {s['coverage_std']:.1f} | {fmt(s['spearman_reward_coverage'])} |")
    lines += ["", "## Reward concentration", ""]
    for s in summaries:
        share = s["top_two_reward_share"]
        if share is not None:
            lines.append(f"- {s['mode']}/{s['model']}: top two seeds account for {share:.1%} of total reward.")

    lines += ["", "## Paired model comparisons", "",
              "Same-seed differences within each mode. A reward/coverage trade-off is counted only when one increases and the other decreases.", ""]
    for mode in draft.MODES:
        for first, second in itertools.combinations(draft.MODELS, 2):
            a = {r["seed"]: r for r in runs if r["mode"] == mode and r["model"] == first}
            b = {r["seed"]: r for r in runs if r["mode"] == mode and r["model"] == second}
            seeds = sorted(a.keys() & b.keys())
            dc = np.array([a[s]["coverage"] - b[s]["coverage"] for s in seeds])
            dr = np.array([a[s]["reward"] - b[s]["reward"] for s in seeds])
            lines.append(f"- {mode}: {first} minus {second}: mean coverage difference {dc.mean():+.1f}, "
                         f"mean reward difference {dr.mean():+.1f}; opposite signs in {int((dc * dr < 0).sum())}/{len(seeds)} pairs.")
    expected = len(runs) * (STEP // window_size)
    lines += ["", "## Reading the results", "",
              f"- Window analysis uses {len(windows)}/{expected} exact-boundary windows; missing boundaries are omitted, never interpolated.",
              "- Compare the scatter plots within each mode and model. A pooled correlation can reflect model differences rather than a within-model trade-off.",
              "- Correlations use average ranks for tied rewards; constant reward or coverage makes rho undefined. Six seeds per group are descriptive evidence, not a causal test.",
              "- Window coverage is the increase in cumulative coverage, not the number of distinct cells revisited during the window. It naturally declines as exploration saturates.",
              "- The first reward is localized only to a logging interval; its upper endpoint is not the exact target-hit step.",
              "- Positive reward does not imply discovering all three targets: re-entry can repeatedly reward the same target. Check target hit counts and dominant-target shares in runs.csv.",
              "- Means can be dominated by a few reward-farming runs. Read medians, zero/low-positive counts, and concentration alongside the mean.",
              "- Observed low coverage in high-reward runs is an association; these plots alone do not establish that receiving reward caused exploration to stop."]
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--refresh", action="store_true")
    source.add_argument("--offline", action="store_true")
    parser.add_argument("--low-reward", type=float, default=10,
                        help="Upper bound of the low-positive reward bin; default 10")
    parser.add_argument("--window", type=int, default=10000,
                        help="Window size in steps; must divide 150000")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.low_reward) or args.low_reward < 1:
        parser.error("--low-reward must be finite and >= 1")
    if args.window < 1 or STEP % args.window:
        parser.error("--window must be a positive divisor of 150000")
    specs = json.loads((draft.ROOT / "experiments/maze_custom_v1.json").read_text())["runs"]
    specs = [s for s in specs if s["model"] in draft.MODELS and s["mode"] in draft.MODES and s["steps"] == STEP]
    if (len(specs) != 54 or len({s["run_id"] for s in specs}) != 54
            or any(len({s["seed"] for s in specs if s["mode"] == mode and s["model"] == model}) != 6
                   for mode in draft.MODES for model in draft.MODELS)):
        raise ValueError("Expected 54 distinct runs, six seeds for each model/mode")
    documents = load_histories(specs, args.refresh, args.offline)
    runs, windows = make_records(documents, args.window)
    summaries = summarize(runs, args.low_reward)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "runs.csv", runs)
    write_csv(OUTPUT_DIR / "summary.csv", summaries)
    write_csv(OUTPUT_DIR / "windows.csv", windows)
    write_report(runs, windows, summaries, args.low_reward, args.window)
    plot(runs, windows, args.low_reward, args.window, args.no_show)
    print(f"Saved trade-off analysis: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
