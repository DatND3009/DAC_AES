import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np


API_KEY = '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'
BASE_URL = "https://api.forge.coreweave.com"
PROJECT = "datndteam/DAC_AES"
ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "results" / "wandb_cache"
REPORTS_ROOT = ROOT / "reports"
PROTOCOL = "maze_custom_v3_refine"
PROTOCOL_REVISION = 1
REPORT_TITLE = "Maze custom v3 refine: SAlpha, 2 targets, reset on reward"
STEP = 150_000
INTERVAL = 1_000
PHASE_LENGTH = 30_000
DRIFT_STEPS = (30_000, 60_000, 90_000, 120_000)
GRID = np.arange(INTERVAL, STEP + 1, INTERVAL)
SEEDS = set(range(42, 48))
MODELS = ("sac", "dac", "dac_dynamic_beta", "dac_dynamic_alpha", "dac_dynamic_alpha_beta")
MODES = ("steady", "drift_random", "drift_fixed")
DRIFT_MODES = ("drift_random", "drift_fixed")
LABELS = {"sac": "SAC v2", "dac": "DAC", "dac_dynamic_beta": "DAC dynamic beta",
          "dac_dynamic_alpha": "DAC dynamic alpha", "dac_dynamic_alpha_beta": "DAC dynamic alpha+beta"}
ROW_LABELS = {name: label.replace(" dynamic ", " dynamic\n") for name, label in LABELS.items()}
FIELDS = {"reward": "train/total_reward", "coverage": "exploration/visited_cells",
          "phase_cells": "exploration/phase_cells"}
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")


class MissingHistoriesError(RuntimeError):
    def __init__(self, message, api=None):
        super().__init__(message)
        self.api = api


def get_api():
    import wandb

    key = (os.environ.get("WANDB_API_KEY") or API_KEY).strip()
    if not key:
        raise RuntimeError("Set API_KEY in draft/draft1.py or WANDB_API_KEY")
    return wandb.Api(api_key=key, overrides={"base_url": BASE_URL}, timeout=60)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_manifest(version="v3_refine"):
    if version != "v3_refine":
        raise ValueError("This script plots maze custom v3 refine")
    path = ROOT / "experiments" / f"{PROTOCOL}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    specs = manifest["runs"]
    if manifest.get("protocol") != PROTOCOL or manifest.get("total_steps") != STEP:
        raise ValueError(f"{path.name}: wrong protocol or training horizon")
    if tuple(manifest.get("drift_steps", [])) != DRIFT_STEPS:
        raise ValueError(f"{path.name}: expected drift at 30k/60k/90k/120k")
    if (manifest.get("protocol_revision") != PROTOCOL_REVISION or manifest.get("target_count") != 2
            or manifest.get("target_rooms") != [1, 2] or manifest.get("reset_position") != [0.5, 0.5]
            or manifest.get("episode_length") is not None or manifest.get("episode_end") != "target_hit"):
        raise ValueError("Custom v3 refine must use revision 1: two adjacent-room targets and reward-ended episodes")
    if (manifest.get("action_processing", {}).get("method") != "salpha_first_contact_backoff"
            or manifest["action_processing"].get("numerics_version") != 7):
        raise ValueError("Expected the SAlpha v3 refine manifest")
    if len(specs) != 90 or {r["run_id"] for r in specs} != {f"maze_{i}" for i in range(431, 521)}:
        raise ValueError(f"{path.name}: expected 90 distinct runs")
    if Counter((r["model"], r["mode"]) for r in specs) != Counter({(m, d): 6 for m in MODELS for d in MODES}):
        raise ValueError(f"{path.name}: expected five models, three modes and six seeds")
    for model in MODELS:
        for mode in MODES:
            if {r["seed"] for r in specs if r["model"] == model and r["mode"] == mode} != SEEDS:
                raise ValueError(f"{model}/{mode}: expected seeds 42–47 exactly once")
    for spec in specs:
        if (spec.get("protocol_revision") != PROTOCOL_REVISION
                or spec.get("steps") != STEP or spec.get("door_drift") != (spec["mode"] != "steady")
                or spec.get("target_mode") != ("episode" if spec["mode"] == "drift_random" else "fixed")):
            raise ValueError(f"{spec['run_id']}: inconsistent experiment settings")
    return manifest


def normalize_history(rows, spec):
    merged = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid history row")
        step = row.get("step")
        if not finite(step) or not float(step).is_integer() or not 0 <= step <= STEP:
            continue
        point = merged.setdefault(int(step), {"step": int(step)})
        for field in FIELDS:
            value = row.get(field)
            if finite(value):
                point[field] = float(value)
    missing = []
    for step in GRID:
        row = merged.get(int(step), {})
        required = ("reward", "coverage") if spec["mode"] == "steady" else tuple(FIELDS)
        missing.extend(f"{step}:{field}" for field in required if field not in row)
    if missing:
        raise ValueError(f"{spec['run_id']}: missing logged values {', '.join(missing[:6])} ({len(missing)} total)")
    history = [merged[int(step)] for step in GRID]
    for row in history:
        for name in ("coverage", "phase_cells"):
            if name in row and (not row[name].is_integer() or not 0 <= row[name] <= 10000):
                raise ValueError(f"{spec['run_id']}: invalid {name} at {row['step']}")
        if not row["reward"].is_integer() or not 0 <= row["reward"] <= row["step"]:
            raise ValueError(f"{spec['run_id']}: invalid cumulative reward")
        if "phase_cells" in row and row["phase_cells"] > row["coverage"]:
            raise ValueError(f"{spec['run_id']}: phase coverage exceeds cumulative coverage")
    for previous, current in zip(history, history[1:]):
        if any(previous[field] > current[field] for field in ("reward", "coverage")):
            raise ValueError(f"{spec['run_id']}: cumulative reward or coverage decreases")
        same_phase = (previous["step"] - 1) // PHASE_LENGTH == (current["step"] - 1) // PHASE_LENGTH
        if spec["mode"] != "steady" and same_phase and previous["phase_cells"] > current["phase_cells"]:
            raise ValueError(f"{spec['run_id']}: phase coverage decreases within a phase")
    return history


def cached_history(manifest, spec):
    protocol = manifest["protocol"]
    path = CACHE_ROOT / protocol / f"{spec['run_id']}.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        expected = {"cache_version": 2, "protocol": protocol, "base_url": BASE_URL, "project": PROJECT,
                    "state": "finished", "interval": INTERVAL, "fields": FIELDS, **spec}
        if any(document.get(key) != value for key, value in expected.items()) or not document.get("wandb_id"):
            return None
        if not matches_spec(SimpleNamespace(**document), manifest, spec):
            return None
        document["history"] = normalize_history(document["history"], spec)
        return document
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


def matches_spec(run, manifest, spec):
    config = run.config
    if not isinstance(config, dict):
        return False
    env, mode, variant, training = (config.get(key, {}) for key in ("env", "mode", "variant", "training"))
    if not all(isinstance(item, dict) for item in (env, mode, variant, training)):
        return False
    if (manifest["protocol"] != PROTOCOL or env.get("protocol_revision") != PROTOCOL_REVISION
            or env.get("episode_length") is not None
            or env.get("fixed_targets") != manifest["fixed_targets"]):
        return False
    group = manifest["wandb_group"].replace("${mode.name}", spec["mode"])
    processing = manifest["action_processing"]
    return (run.state == "finished" and run.group == group
            and config.get("seed") == spec["seed"] and variant.get("name") == spec["model"]
            and training.get("total_steps") == STEP and mode.get("name") == spec["mode"]
            and env.get("_target_", "").endswith(".MazeCustomV3Refine")
            and training.get("action_processing_method") == "salpha"
            and training.get("action_processing_version") == processing["numerics_version"]
            and env.get("wall_backoff") == processing["wall_backoff"]
            and tuple(env.get("drift_steps", [])) == DRIFT_STEPS
            and env.get("door_drift") == spec["door_drift"] and env.get("target_mode") == spec["target_mode"]
            and env.get("door_min_jump") == manifest["door_min_jump"])


def load_histories(manifest, refresh=False, offline=False, api=None):
    documents = {}
    for spec in manifest["runs"]:
        cached = None if refresh else cached_history(manifest, spec)
        if cached is not None:
            documents[spec["run_id"]] = cached
    missing = {r["run_id"]: r for r in manifest["runs"] if r["run_id"] not in documents}
    reasons = {name: "missing or invalid cache (--offline)" if offline else "not found on W&B"
               for name in missing}
    print(f"{manifest['protocol']}: cached {len(documents)}/90, missing {len(missing)}", flush=True)
    if missing and not offline:
        api = api or get_api()
        runs = api.runs(PROJECT, filters={"displayName": {"$in": list(missing)}},
                        order="-created_at", per_page=100)
        for run in runs:
            spec = missing.get(run.name)
            if spec is None:
                continue
            if run.state != "finished":
                reasons[run.name] = f"state={run.state}, env_step={run.summary.get('env_step', 'unknown')}"
                continue
            if not matches_spec(run, manifest, spec):
                reasons[run.name] = "finished run does not match the manifest configuration/group"
                continue
            def rows():
                for raw in run.scan_history(page_size=1000, use_cache=False):
                    yield {"step": raw.get("env_step"), **{local: raw.get(remote) for local, remote in FIELDS.items()}}
            try:
                history = normalize_history(rows(), spec)
            except ValueError as error:
                print(f"Skipped {run.name} ({run.id}): {error}", flush=True)
                reasons[run.name] = str(error)
                continue
            document = {"cache_version": 2, "protocol": manifest["protocol"], "base_url": BASE_URL,
                        "project": PROJECT, "state": run.state, "interval": INTERVAL, "fields": FIELDS,
                        **spec, "wandb_id": run.id, "group": run.group, "config": dict(run.config), "history": history}
            path = CACHE_ROOT / manifest["protocol"] / f"{run.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            documents[run.name] = document
            del missing[run.name]
            print(f"[{len(documents)}/90] {run.name}: {spec['model']}/{spec['mode']}, seed {spec['seed']}", flush=True)
            if not missing:
                break
    if missing:
        lines = [f"{manifest['protocol']}: {len(documents)}/90 complete histories; report not generated."]
        for name, spec in missing.items():
            lines.append(f"  {name}: {spec['model']}/{spec['mode']}, seed {spec['seed']}: {reasons[name]}")
        lines.append("Each panel requires all six seeds. Complete or correct the listed runs, then rerun; valid caches are reused.")
        raise MissingHistoriesError("\n".join(lines), api)
    return documents, api


def statistics(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected six finite seed curves")
    variance = values.var(axis=0, ddof=1)
    return {"mean": values.mean(axis=0), "variance": variance, "std": np.sqrt(variance)}


def aggregate(manifest, documents):
    grouped = {}
    for model in MODELS:
        for mode in MODES:
            specs = sorted((r for r in manifest["runs"] if r["model"] == model and r["mode"] == mode), key=lambda r: r["seed"])
            arrays = {field: np.array([[point[field] for point in documents[r["run_id"]]["history"]] for r in specs])
                      for field in (("reward", "coverage") if mode == "steady" else tuple(FIELDS))}
            cumulative_reward = np.column_stack([np.zeros(6), arrays["reward"]])
            cumulative_coverage = np.column_stack([np.zeros(6), arrays["coverage"]])
            item = {"positive": int(np.count_nonzero(arrays["reward"][:, -1] > 0)), "phases": {},
                    **{field: statistics(arrays[field]) for field in ("reward", "coverage")}}
            if mode in DRIFT_MODES:
                size = PHASE_LENGTH // INTERVAL
                for phase in range(5):
                    start, stop = phase * size, (phase + 1) * size
                    phase_reward = cumulative_reward[:, stop] - cumulative_reward[:, start]
                    reward_rate = np.diff(cumulative_reward[:, start:stop + 1], axis=1)
                    phase_coverage = np.column_stack([np.zeros(6), arrays["phase_cells"][:, start:stop]])
                    item["phases"][phase] = {"positive": int(np.count_nonzero(phase_reward > 0)),
                                             "phase_cells": statistics(phase_coverage),
                                             "reward_per_1k": statistics(reward_rate),
                                             "reward_totals": phase_reward,
                                             "coverage_totals": phase_coverage[:, -1],
                                             "new_cells": cumulative_coverage[:, stop] - cumulative_coverage[:, start]}
            grouped[model, mode] = item
    return grouped


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_tables(directory, manifest, documents, grouped):
    curves, phase_curves, runs, phases = [], [], [], []
    for model in MODELS:
        for mode in MODES:
            item = grouped[model, mode]
            for metric in ("reward", "coverage"):
                for index, step in enumerate(GRID):
                    curves.append({"model": model, "mode": mode, "metric": metric, "step": int(step),
                                   "n_seeds": 6, "positive_reward_seeds": item["positive"],
                                   **{key: float(item[metric][key][index]) for key in ("mean", "std", "variance")}})
            for phase, data in item["phases"].items():
                for metric, elapsed in (("phase_cells", np.arange(0, PHASE_LENGTH + 1, INTERVAL)),
                                        ("reward_per_1k", np.arange(INTERVAL, PHASE_LENGTH + 1, INTERVAL))):
                    for index, step in enumerate(elapsed):
                        phase_curves.append({"model": model, "mode": mode, "phase": phase + 1,
                                             "phase_start": phase * PHASE_LENGTH, "elapsed_steps": int(step),
                                             "metric": metric, "n_seeds": 6, "positive_reward_seeds": data["positive"],
                                             **{key: float(data[metric][key][index]) for key in ("mean", "std", "variance")}})
    for spec in manifest["runs"]:
        document = documents[spec["run_id"]]
        final = document["history"][-1]
        runs.append({"run_id": spec["run_id"], "model": spec["model"], "mode": spec["mode"], "seed": spec["seed"],
                     "wandb_id": document["wandb_id"], "reward": final["reward"], "visited_cells": final["coverage"],
                     "positive_reward": final["reward"] > 0})
        if spec["mode"] in DRIFT_MODES:
            seed_index = sorted(SEEDS).index(spec["seed"])
            for phase, data in grouped[spec["model"], spec["mode"]]["phases"].items():
                phases.append({"run_id": spec["run_id"], "model": spec["model"], "mode": spec["mode"],
                               "seed": spec["seed"], "phase": phase + 1, "start": phase * PHASE_LENGTH,
                               "stop": (phase + 1) * PHASE_LENGTH, "reward": float(data["reward_totals"][seed_index]),
                               "visited_cells_in_phase": float(data["coverage_totals"][seed_index]),
                               "globally_new_cells": float(data["new_cells"][seed_index])})
    for filename, rows in (("runs.csv", runs), ("curves_mean_std.csv", curves),
                           ("phase_curves_mean_std.csv", phase_curves), ("phase_runs.csv", phases)):
        write_csv(directory / filename, rows)


def line_band(ax, steps, stats, color, label):
    mean, std = stats["mean"], stats["std"]
    ax.plot(steps, mean, color=color, linewidth=1.7, label=label)
    ax.fill_between(steps, mean - std, mean + std, color=color, alpha=.14, linewidth=0)


def style_axis(ax, limit):
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ax.set_xlim(0, limit)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", alpha=.2)
    ax.tick_params(labelsize=8)


def plot_grids(directory, manifest, grouped, no_show=False):
    import matplotlib
    if no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocol = manifest["protocol"]
    generated = []
    for metric, ylabel in (("reward", "Cumulative reward across episodes"), ("coverage", "Cumulative unique visited cells")):
        fig, axes = plt.subplots(5, 3, figsize=(17, 17), sharex=True,
                                 sharey="row" if metric == "reward" else True, layout="constrained")
        for row, model in enumerate(MODELS):
            for column, mode in enumerate(MODES):
                ax = axes[row, column]
                item = grouped[model, mode]
                label = f"Reward > 0: {item['positive']}/6 seeds" if metric == "reward" else "Mean ± 1 SD (6 seeds)"
                line_band(ax, GRID, item[metric], COLORS[row], label)
                if mode in DRIFT_MODES:
                    for boundary in DRIFT_STEPS:
                        ax.axvline(boundary, color="0.5", linestyle="--", linewidth=.7, alpha=.5)
                if row == 0:
                    ax.set_title(mode, fontsize=11)
                if column == 0:
                    ax.set_ylabel(ROW_LABELS[model], fontsize=10)
                style_axis(ax, STEP)
                ax.legend(fontsize=8, frameon=False, loc="upper left")
        for ax in axes.flat:
            ax.set_ylim(bottom=0)
        fig.suptitle(f"{REPORT_TITLE}\n{ylabel}, mean ± 1 SD across six seeds per panel", fontsize=14)
        fig.supxlabel("Environment steps")
        fig.supylabel(ylabel)
        filename = f"{protocol}_{metric}_mean_std_5x3.png"
        fig.savefig(directory / filename, dpi=240)
        generated.append(filename)
        if not no_show:
            plt.show()
        plt.close(fig)
    for metric, ylabel in (("phase_cells", "Unique cells visited since phase start"),
                           ("reward_per_1k", "Reward per 1,000 environment steps")):
        fig, axes = plt.subplots(5, 2, figsize=(15, 18), sharex=True, sharey="row", layout="constrained")
        for row, model in enumerate(MODELS):
            for column, mode in enumerate(DRIFT_MODES):
                ax = axes[row, column]
                for phase, data in grouped[model, mode]["phases"].items():
                    steps = np.arange(0 if metric == "phase_cells" else INTERVAL, PHASE_LENGTH + 1, INTERVAL)
                    label = f"P{phase+1}: {phase*30}–{(phase+1)*30}k"
                    if metric == "reward_per_1k":
                        label += f", reward > 0: {data['positive']}/6"
                    line_band(ax, steps, data[metric], COLORS[phase], label)
                if row == 0:
                    ax.set_title(mode, fontsize=11)
                if column == 0:
                    ax.set_ylabel(ROW_LABELS[model], fontsize=10)
                style_axis(ax, PHASE_LENGTH)
                ax.legend(fontsize=7, frameon=False, loc="upper left")
        for ax in axes.flat:
            ax.set_ylim(bottom=0)
        fig.suptitle(f"{REPORT_TITLE}: phase comparison\n{ylabel}, mean ± 1 SD across six seeds", fontsize=14)
        fig.supxlabel("Environment steps since phase start")
        fig.supylabel(ylabel)
        filename = f"{protocol}_{metric}_phase_comparison_mean_std_5x2.png"
        fig.savefig(directory / filename, dpi=240)
        generated.append(filename)
        if not no_show:
            plt.show()
        plt.close(fig)
    return generated


def export_provenance(directory, manifest, documents, files, created_at):
    source = ROOT / "experiments" / f"{manifest['protocol']}.json"
    metadata = {"created_at_utc": created_at, "protocol": manifest["protocol"],
                "protocol_revision": PROTOCOL_REVISION,
                "target_count": manifest["target_count"], "episode_length": manifest.get("episode_length"),
                "target_rooms": manifest["target_rooms"], "fixed_targets": manifest["fixed_targets"],
                "reset_position": manifest["reset_position"], "episode_end": manifest["episode_end"],
                "target_resampling": manifest["target_resampling"],
                "action_processing": manifest["action_processing"],
                "reward_scope": "Cumulative across all rewarded episode resets in one 150k-step run",
                "project": PROJECT, "base_url": BASE_URL, "metric_fields": FIELDS,
                "total_steps": STEP, "logging_interval": INTERVAL, "drift_steps": DRIFT_STEPS,
                "n_runs": 90, "seeds": sorted(SEEDS), "models": MODELS, "modes": MODES,
                "band": "mean ± 1 sample standard deviation across six seeds", "ddof": 1,
                "reward_positive_rule": "cumulative reward at 150000 > 0",
                "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "files": files, "runs": [{key: d[key] for key in ("run_id", "wandb_id", "model", "mode", "seed", "group")}
                                         for d in sorted(documents.values(), key=lambda d: d["run_id"])]}
    (directory / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    lines = [f"# {REPORT_TITLE}", "", f"Generated {created_at} (UTC).", "",
             "Maze custom v3 refine: SAlpha with two targets in the right and upper rooms; no targets in the start or diagonal rooms.",
             "Gaussian actions are projected along their ray, with wall backoff. Environment, replay and losses use processed actions.",
             "A +1 target hit ends the episode and resets the agent to (0.5, 0.5). There is no episode step limit; the run lasts 150,000 steps.",
             "drift_random resamples both targets after each rewarded reset. steady and drift_fixed keep both targets fixed.", "",
             "90 complete runs. Five model rows, three mode columns, six seeds (42–47) per panel.",
             "Curves use logged values without interpolation or smoothing. Bands are mean ± 1 sample SD (ddof=1).",
             "All six seeds, including zero-reward seeds, contribute to every mean. Negative parts of SD bands are clipped by the zero lower axis.", "",
             "## Full-run curves", "",
             "Reward is train/total_reward, accumulated from the start of the run across all episode resets. Reward legends count seeds with final reward > 0.",
             "Visited cells is exploration/visited_cells, accumulated from the start of the run. Dashed lines mark door changes.",
             "Reward panels share the y scale within each model row; visited-cell panels share one y scale.", "",
             "## Phase comparisons", "",
             "Only drift_random and drift_fixed are included. P1 covers actions 1–30k, P2 30k+1–60k, through P5 120k+1–150k.",
             "The five phase curves share elapsed steps since their own phase start. Each curve still averages the same six seeds.",
             "Phase cells counts all distinct cells visited within that phase, including cells explored in earlier phases. Its value at elapsed step zero is zero by definition.",
             "Reward per 1k is the difference of cumulative rewards at exact consecutive 1,000-step boundaries, so it can decrease after drift.",
             "The 1,000-step window is only for plotting reward rates; it does not limit episode length.",
             "Compare later-phase coverage growth and reward rates with P1 and the earlier phases to assess adaptation. The script does not automatically label a run as recovered.",
             "A boundary value at step 30k belongs to P1; the next logged point belongs to P2. No endpoint from the preceding phase is mixed into the next phase coverage.", "",
             "## Figures", ""]
    for filename in files:
        lines += [f"![{filename}]({filename})", ""]
    lines += ["## Tables", "", "runs.csv: final reward/coverage and W&B run IDs.",
              "curves_mean_std.csv: full-run means, sample variances, SDs and positive-seed counts.",
              "phase_curves_mean_std.csv: phase-aligned statistics.",
              "phase_runs.csv: each seed's phase reward, within-phase coverage and globally new cells.",
              "report.json: experiment settings, source hashes and the exact W&B run IDs used."]
    (directory / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Plot all 90 custom v3 refine SAlpha runs: reward, coverage and phase comparisons, mean ± SD across six seeds.")
    parser.add_argument("--version", choices=("v3_refine",), default="v3_refine", help="Maze custom v3 refine SAlpha")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--refresh", action="store_true")
    source.add_argument("--offline", action="store_true")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_ROOT)
    parser.add_argument("--tag", default="", help="Optional label appended to the timestamped report folder")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.tag and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag) or len(args.tag) > 80):
        parser.error("--tag must be up to 80 letters, digits, underscores, dots or hyphens")
    manifest = load_manifest(args.version)
    try:
        documents, _ = load_histories(manifest, args.refresh, args.offline)
    except MissingHistoriesError as error:
        parser.exit(1, str(error) + "\n")
    grouped = aggregate(manifest, documents)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S_%fZ") + (f"_{args.tag}" if args.tag else "")
    directory = args.reports_dir / PROTOCOL / "reward_coverage" / stamp
    directory.mkdir(parents=True, exist_ok=False)
    export_tables(directory, manifest, documents, grouped)
    files = plot_grids(directory, manifest, grouped, args.no_show)
    export_provenance(directory, manifest, documents, files, now.isoformat())
    print(f"Saved report: {directory}", flush=True)


if __name__ == "__main__":
    main()
