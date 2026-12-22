"""Best final-coverage SAC v2 and fixed-alpha/beta DAC heatmaps.

Run: python draft1.py (uses API_KEY in draft.py).
Add --no-show to save PNGs without opening an OpenCV window.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import wandb

import draft


OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "draft1"
MODELS = ("SAC", "DAC")
SNAPSHOT_STEP = 300000


def select_best(api):
    cached = draft.load_cache()
    names = [name for model in MODELS for name in draft.MODEL_RUN_NAMES[model]]
    runs = draft.select_runs(api, names)
    best = {}
    for run in runs:
        model = draft.RUN_MODELS[run.name]
        history = cached.get(run.name)
        step = run.summary.get(draft.STEP_KEY)
        score = run.summary.get(draft.METRIC)
        try:
            valid = (float(step) == SNAPSHOT_STEP and math.isfinite(float(score))
                     and float(score).is_integer() and 0 <= float(score) <= 10000)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if valid:
            score = int(score)
        else:
            if history is None:
                try:
                    history = draft.read_history(run)
                except RuntimeError as error:
                    print(f"Skip {run.name}: {error}", flush=True)
                    continue
            if SNAPSHOT_STEP not in history or max(history) != SNAPSHOT_STEP:
                continue
            score = int(history[SNAPSHOT_STEP])
            if len(history) >= 2:
                draft.save_cache(run, history, SNAPSHOT_STEP)
        print(f"{model}: {run.name}, seed={run.config.get('seed', '?')}, cells={score}", flush=True)
        # Ties retain the first run in the configured run-name order.
        if model not in best or score > best[model][1]:
            best[model] = (run, score)
    missing = [model for model in MODELS if model not in best]
    if missing:
        raise RuntimeError(f"No finished {SNAPSHOT_STEP}-step run for: {', '.join(missing)}")
    return best


def load_visits(run, score):
    filename = f"visits_{SNAPSHOT_STEP:06d}.npz"
    directory = OUTPUT_DIR / "cache" / run.id
    path = directory / filename
    if not path.exists():
        artifacts = [a for a in run.logged_artifacts() if a.type == "maze-results"]
        if not artifacts:
            raise RuntimeError(f"{run.name}: no maze-results artifact")
        artifact = max(artifacts, key=lambda a: int(a.version.removeprefix("v")))
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Download {run.name}: {artifact.name}/{filename}", flush=True)
        path = Path(artifact.get_entry(filename).download(root=str(directory)))
    else:
        print(f"Cache histogram: {run.name}", flush=True)
    with np.load(path, allow_pickle=False) as data:
        counts = np.array(data["cumulative"], copy=True)
    if (counts.shape != (100, 100) or not np.isfinite(counts).all()
            or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all()
            or counts.sum() != SNAPSHOT_STEP):
        raise ValueError(f"Invalid histogram: {path}")
    actual = int(np.count_nonzero(counts))
    if actual != score:
        raise ValueError(f"{run.name}: histogram covers {actual} cells, W&B reports {score}")
    return counts


def render_heatmap(model, run, score, counts, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(7, 6), dpi=140, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    im = ax.imshow(counts, origin="lower", extent=(0, 100, 0, 100),
                   cmap="hot", vmin=0, vmax=10, interpolation="nearest")
    colorbar = fig.colorbar(im, ax=ax, ticks=[0, 5, 10], extend="max", fraction=0.045)
    colorbar.ax.set_yticklabels(["0", "5", ">=10"])
    colorbar.set_label("Visits per 1 x 1 cell (clipped at 10)")
    label = "SAC v2 (no V)" if model == "SAC" else "DAC (fixed alpha, beta)"
    ax.set(title=f"{label}: best finished seed at 300k\n"
                 f"{run.name}, seed={run.config.get('seed', '?')}, {score} visited cells",
           xlabel="x", ylabel="y", xticks=[0, 50, 100], yticks=[0, 50, 100])
    fig.tight_layout()
    canvas.draw()
    canvas.print_png(str(output))
    return np.asarray(canvas.buffer_rgba()).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if not draft.API_KEY.strip():
        raise RuntimeError("Paste your W&B API key into API_KEY in draft.py")
    api = wandb.Api(api_key=draft.API_KEY.strip(), overrides={"base_url": draft.BASE_URL}, timeout=60)
    selected = select_best(api)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images, metadata = [], {}
    for model in MODELS:
        run, score = selected[model]
        counts = load_visits(run, score)
        path = OUTPUT_DIR / f"{model.lower()}_best_{SNAPSHOT_STEP}.png"
        images.append(render_heatmap(model, run, score, counts, path))
        metadata[model] = {"run_name": run.name, "run_id": run.id, "seed": run.config.get("seed"),
                           "visited_cells": score, "step": SNAPSHOT_STEP, "image": path.name}
        print(f"BEST {model}: {metadata[model]}", flush=True)
    (OUTPUT_DIR / "selection.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not args.no_show:
        import cv2
        combined = cv2.cvtColor(np.concatenate(images, axis=1), cv2.COLOR_RGBA2BGR)
        draft.show_plot(combined, cv2)


if __name__ == "__main__":
    main()
