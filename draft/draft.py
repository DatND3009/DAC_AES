import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


API_KEY = ""  # Dien key tai day, hoac dat bien moi truong WANDB_API_KEY.
BASE_URL = "https://api.forge.coreweave.com"
PROJECT = "datndteam/DAC_AES"
STEP = 150_000
VMAX = 10  # Cung thang mau cho ca 9 heatmap; gia tri >= 10 cung mau.

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "results" / "draft" / "custom_v1"
OUTPUT = ROOT / "results" / "draft" / "heatmaps_150k.png"
MODELS = ("sac", "dac", "dac_dynamic_beta")
MODES = ("steady", "drift_random", "drift_fixed")
LABELS = {"sac": "SAC v2", "dac": "DAC (alpha=0.5, beta=1)",
          "dac_dynamic_beta": "DAC dynamic beta (alpha=0.5)"}


def get_api():
    import wandb

    key = (os.environ.get("WANDB_API_KEY") or API_KEY).strip()
    if not key:
        raise RuntimeError("Set API_KEY in draft/draft.py or WANDB_API_KEY to download missing data")
    return wandb.Api(api_key=key, overrides={"base_url": BASE_URL}, timeout=60)


def coverage_value(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not number.is_integer() or not 0 <= number <= 10000:
        return None
    return int(number)


def cached_candidate(spec):
    """Reuse a complete, source-matched history if one was already downloaded."""
    path = DATA_DIR / "cache" / f"{spec['run_id']}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("base_url") != BASE_URL or data.get("project") != PROJECT
                or data.get("state") != "finished" or data.get("run_name") != spec["run_id"]
                or data.get("model") != spec["model"] or data.get("mode") != spec["mode"]
                or data.get("group") != f"maze_custom_v1_{spec['mode']}"
                or data.get("seed") != spec["seed"] or data.get("required_steps") != STEP):
            return None
        row = next(r for r in data["history"] if r["step"] == STEP)
        score = coverage_value(row.get("coverage"))
        if score is None:
            return None
        return {**spec, "wandb_id": data["wandb_id"], "score": score}
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return None


def final_coverage(run):
    """Read coverage at exactly 150k, never a sampled/interpolated value."""
    if run.summary.get("env_step") == STEP:
        score = coverage_value(run.summary.get("exploration/visited_cells"))
        if score is not None:
            return score
    score = None
    for row in run.scan_history(keys=["env_step", "exploration/visited_cells"],
                                page_size=1000, use_cache=False):
        if row.get("env_step") == STEP:
            value = coverage_value(row.get("exploration/visited_cells"))
            if value is not None:
                score = value
    return score


def select_best(specs, refresh):
    candidates = {}
    for spec in specs:
        cached = None if refresh else cached_candidate(spec)
        if cached is not None:
            candidates[spec["run_id"]] = cached
    missing = {s["run_id"]: s for s in specs if s["run_id"] not in candidates}
    api = None
    if missing:
        api = get_api()
        runs = api.runs(PROJECT, filters={"displayName": {"$in": list(missing)},
                                         "state": "finished"}, order="-created_at", per_page=60)
        seen = set()
        for run in runs:
            spec = missing.get(run.name)
            if spec is None or run.name in seen or run.group != f"maze_custom_v1_{spec['mode']}":
                continue
            config = run.config
            if (config.get("seed") != spec["seed"]
                    or config.get("training", {}).get("total_steps") != STEP
                    or config.get("variant", {}).get("name") != spec["model"]
                    or config.get("mode", {}).get("name") != spec["mode"]):
                continue
            score = final_coverage(run)
            if score is None:
                continue
            seen.add(run.name)
            candidates[run.name] = {**spec, "wandb_id": run.id, "score": score}

    best = {}
    for mode in MODES:
        for model in MODELS:
            eligible = [r for r in candidates.values() if r["mode"] == mode and r["model"] == model]
            if not eligible:
                raise RuntimeError(f"No complete 150k-step run for {mode}/{model}")
            # Neu bang coverage thi chon seed nho hon de ket qua lap lai duoc.
            chosen = max(eligible, key=lambda r: (r["score"], -r["seed"]))
            best[(mode, model)] = chosen
            print(f"{mode}/{model}: {chosen['run_id']}, seed={chosen['seed']}, "
                  f"cells={chosen['score']} (best of {len(eligible)} finished seeds)", flush=True)
    return best, api


def load_counts(run, api):
    directory = DATA_DIR / "artifacts" / run["wandb_id"]
    metadata_path = directory / "run.json"
    history_path = directory / "visited_cells.npy"
    snapshot_path = directory / f"visits_{STEP:06d}.npz"

    if not metadata_path.exists() or not (history_path.exists() or snapshot_path.exists()):
        api = api or get_api()
        remote = api.run(f"{PROJECT}/{run['wandb_id']}")
        artifacts = [a for a in remote.logged_artifacts() if a.type == "maze-results"]
        if not artifacts:
            raise RuntimeError(f"{run['run_id']}: no maze-results artifact")
        artifact = max(artifacts, key=lambda a: int(a.version.removeprefix("v")))
        directory.mkdir(parents=True, exist_ok=True)
        if not metadata_path.exists():
            artifact.get_entry("run.json").download(root=str(directory))
        if not history_path.exists() and not snapshot_path.exists():
            entries = artifact.manifest.entries
            filename = "visited_cells.npy" if "visited_cells.npy" in entries else snapshot_path.name
            print(f"Download {run['run_id']}: {filename}", flush=True)
            artifact.get_entry(filename).download(root=str(directory))

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = metadata.get("config", {})
    if config.get("seed") != run["seed"] or config.get("training", {}).get("total_steps") != STEP:
        raise ValueError(f"{run['run_id']}: artifact does not match the selected run")

    if history_path.exists():
        cells = np.load(history_path, mmap_mode="r", allow_pickle=False)
        shape = tuple(metadata["visit_history"]["grid_shape"])
        if (cells.ndim != 1 or len(cells) < STEP or not np.issubdtype(cells.dtype, np.integer)
                or np.any(cells[:STEP] < 0) or np.any(cells[:STEP] >= np.prod(shape))):
            raise ValueError(f"{run['run_id']}: invalid or incomplete visit history")
        counts = np.bincount(cells[:STEP], minlength=int(np.prod(shape))).reshape(shape)
    else:
        with np.load(snapshot_path, allow_pickle=False) as data:
            counts = data["cumulative"].copy()

    if (counts.shape != (100, 100) or not np.isfinite(counts).all() or (counts < 0).any()
            or not np.equal(counts, np.floor(counts)).all() or counts.sum() != STEP
            or np.count_nonzero(counts) != run["score"]):
        raise ValueError(f"{run['run_id']}: heatmap disagrees with the 150k-step coverage")
    return counts, api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Query W&B instead of cached histories")
    parser.add_argument("--no-show", action="store_true", help="Save PNG without opening a window")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "experiments/maze_custom_v1.json").read_text())["runs"]
    specs = [r for r in manifest if r["mode"] in MODES and r["model"] in MODELS and r["steps"] == STEP]
    if len(specs) != 54 or any(sum(r["mode"] == mode and r["model"] == model for r in specs) != 6
                               for mode in MODES for model in MODELS):
        raise ValueError("Expected 9 combinations with 6 seeds each in the manifest")
    best, api = select_best(specs, args.refresh)
    heatmaps = {}
    for key, run in best.items():
        heatmaps[key], api = load_counts(run, api)

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13, 12), layout="constrained")
    for row, mode in enumerate(MODES):
        for col, model in enumerate(MODELS):
            run = best[(mode, model)]
            ax = axes[row, col]
            image = ax.imshow(heatmaps[(mode, model)], origin="lower", extent=(0, 100, 0, 100),
                              cmap="hot", vmin=0, vmax=VMAX, interpolation="nearest")
            ax.set(title=f"{mode} / {LABELS[model]}\n"
                         f"{run['run_id']}, seed {run['seed']}, {run['score']} cells",
                   xlabel="x", ylabel="y", xticks=[0, 50, 100], yticks=[0, 50, 100])
    bar = fig.colorbar(image, ax=axes, shrink=.6, ticks=[0, 5, VMAX], extend="max")
    bar.ax.set_yticklabels(["0", "5", f">={VMAX}"])
    bar.set_label("Visits per 1 x 1 cell")
    fig.suptitle("Best final-coverage seed for each model/mode at 150k steps", fontsize=14)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=160)
    print(f"Saved: {OUTPUT}", flush=True)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
