import argparse
import csv
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import draft1 as curves
else:
    import draft1 as curves


API_KEY = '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'
BASE_URL = curves.BASE_URL
PROJECT = curves.PROJECT
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = curves.PROTOCOL
STEP = 150_000
MODELS = curves.MODELS
MODES = curves.MODES
LABELS = curves.ROW_LABELS
ARTIFACTS_DIR = curves.CACHE_ROOT / PROTOCOL / "artifacts"
REPORTS_ROOT = ROOT / "reports"


def get_api():
    import wandb

    key = (os.environ.get("WANDB_API_KEY") or API_KEY).strip()
    if not key:
        raise RuntimeError("Set API_KEY in draft/draft.py or WANDB_API_KEY")
    return wandb.Api(api_key=key, overrides={"base_url": BASE_URL}, timeout=60)


def select_zero_reward(manifest, documents):
    groups = {}
    for model in MODELS:
        for mode in MODES:
            specs = sorted((r for r in manifest["runs"] if r["model"] == model and r["mode"] == mode),
                           key=lambda r: r["seed"])
            if len(specs) != 6 or {r["seed"] for r in specs} != curves.SEEDS:
                raise ValueError(f"{model}/{mode}: expected all six seeds")
            selected = []
            for spec in specs:
                document = documents[spec["run_id"]]
                final = next((r for r in document["history"] if r["step"] == STEP), None)
                if final is None or not curves.finite(final.get("reward")) or final["reward"] < 0:
                    raise ValueError(f"{spec['run_id']}: final reward is missing or invalid")
                if final["reward"] == 0:
                    selected.append(spec)
            groups[model, mode] = {"specs": specs, "selected": selected, "counts": None, "sources": []}
            print(f"{model}/{mode}: zero reward {len(selected)}/6; selected seeds {[r['seed'] for r in selected]}", flush=True)
    return groups


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_entry(artifact, filename, directory):
    for attempt in range(3):
        try:
            return artifact.get_entry(filename).download(root=str(directory))
        except Exception as error:
            if attempt == 2:
                raise
            print(f"Retry {attempt+1}/2 downloading {filename}: {type(error).__name__}", flush=True)
            time.sleep(attempt+1)


def cache_diagnostic_artifact(manifest, spec, document, api):
    directory = ARTIFACTS_DIR / document["wandb_id"]
    filenames = ("run.json", "visited_cells.npy", "coverage.jsonl", "events.jsonl", "episodes.jsonl")
    if all((directory / name).is_file() for name in (*filenames, "artifact_source.json")):
        metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        candidate = SimpleNamespace(state="finished", group=document["group"], config=metadata["config"])
        if metadata.get("wandb_run_id") == document["wandb_id"] and curves.matches_spec(candidate, manifest, spec):
            return directory
    remote = api.run(f"{PROJECT}/{document['wandb_id']}")
    if remote.name != spec["run_id"] or not curves.matches_spec(remote, manifest, spec):
        raise ValueError(f"{spec['run_id']}: diagnostic artifact run does not match manifest")
    collection = f"{PROJECT}/{document['wandb_id']}-results"
    artifacts = [a for a in remote.logged_artifacts() if a.type == "maze-results" and not a.is_link
                 and a.source_qualified_name.rsplit(":", 1)[0] == collection]
    if not artifacts:
        raise ValueError(f"{spec['run_id']}: no run-owned result artifact")
    artifact = max(artifacts, key=lambda a: int(a.source_version.removeprefix("v")))
    absent = [name for name in filenames if name not in artifact.manifest.entries]
    if absent:
        raise ValueError(f"{spec['run_id']}: missing diagnostic files {absent}")
    directory.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        download_entry(artifact, name, directory)
    source = {"wandb_id": document["wandb_id"], "artifact_id": artifact.id,
              "artifact_name": artifact.source_qualified_name, "visits_file": "visited_cells.npy"}
    (directory / "artifact_source.json").write_text(json.dumps(source, indent=2)+"\n", encoding="utf-8")
    return directory


def load_counts(manifest, spec, document, api=None, offline=False, refresh=False):
    run_id = document["wandb_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError(f"{spec['run_id']}: invalid W&B ID")
    directory = ARTIFACTS_DIR / run_id
    metadata_path = directory / "run.json"
    trajectory_path = directory / "visited_cells.npy"
    snapshot_path = directory / f"visits_{STEP:06d}.npz"
    identity_path = directory / "artifact_source.json"
    complete = metadata_path.is_file() and (trajectory_path.is_file() or snapshot_path.is_file())
    if refresh or not complete:
        if offline:
            raise FileNotFoundError(f"{spec['run_id']}: cached run.json and visit data are required for --offline")
        api = api or get_api()
        remote = api.run(f"{PROJECT}/{run_id}")
        if remote.name != spec["run_id"] or not curves.matches_spec(remote, manifest, spec):
            raise ValueError(f"{spec['run_id']}: remote run no longer matches the v3 refine SAlpha manifest")
        collection = f"{PROJECT}/{run_id}-results"
        artifacts = [artifact for artifact in remote.logged_artifacts()
                     if artifact.type == "maze-results" and not artifact.is_link
                     and artifact.source_qualified_name.rsplit(":", 1)[0] == collection]
        if not artifacts:
            raise ValueError(f"{spec['run_id']}: no run-owned maze-results artifact")
        artifact = max(artifacts, key=lambda a: int(a.source_version.removeprefix("v")))
        entries = artifact.manifest.entries
        filename = "visited_cells.npy" if "visited_cells.npy" in entries else snapshot_path.name
        if "run.json" not in entries or filename not in entries:
            raise ValueError(f"{spec['run_id']}: artifact has no run metadata or exact 150k visit data")
        directory.mkdir(parents=True, exist_ok=True)
        download_entry(artifact, "run.json", directory)
        download_entry(artifact, filename, directory)
        source = {"wandb_id": run_id, "artifact_id": artifact.id,
                  "artifact_name": artifact.source_qualified_name, "visits_file": filename}
        identity_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    source = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else {}
    if source and source.get("wandb_id") != run_id:
        raise ValueError(f"{spec['run_id']}: cached artifact identity does not match its W&B run")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    candidate = SimpleNamespace(state="finished", group=document["group"], config=metadata.get("config", {}))
    if metadata.get("wandb_run_id") != run_id or not curves.matches_spec(candidate, manifest, spec):
        raise ValueError(f"{spec['run_id']}: artifact is not from the v3 refine SAlpha run")
    filename = source.get("visits_file") or (trajectory_path.name if trajectory_path.exists() else snapshot_path.name)
    if filename not in (trajectory_path.name, snapshot_path.name):
        raise ValueError("Unexpected cached visit filename")
    visits_path = directory / filename
    if filename == trajectory_path.name:
        if metadata.get("visit_history", {}).get("grid_shape") != [100, 100]:
            raise ValueError(f"{spec['run_id']}: expected a 100x100 visit grid")
        cells = np.load(visits_path, mmap_mode="r", allow_pickle=False)
        if (cells.ndim != 1 or cells.dtype != np.dtype("<u2") or len(cells) < STEP
                or np.any(cells[:STEP] >= 10000)):
            raise ValueError(f"{spec['run_id']}: invalid or incomplete uint16 trajectory")
        counts = np.bincount(cells[:STEP], minlength=10000).reshape(100, 100)
    else:
        with np.load(visits_path, allow_pickle=False) as snapshot:
            counts = snapshot["cumulative"].copy()
    final = next(r for r in document["history"] if r["step"] == STEP)
    if (counts.shape != (100, 100) or not np.isfinite(counts).all() or (counts < 0).any()
            or not np.equal(counts, np.floor(counts)).all() or counts.sum() != STEP
            or np.count_nonzero(counts) != final["coverage"] or final["reward"] != 0):
        raise ValueError(f"{spec['run_id']}: visit histogram disagrees with its 150k history")
    source.update(run_id=spec["run_id"], wandb_id=run_id, visits_file=filename,
                  run_json_sha256=file_hash(metadata_path), visits_sha256=file_hash(visits_path))
    return counts.astype(np.int64), source, api


def pool_heatmaps(groups, manifest, documents, api, offline=False, refresh=False):
    selected_count = sum(len(group["selected"]) for group in groups.values())
    loaded = 0
    for group in groups.values():
        if not group["selected"]:
            continue
        pooled = np.zeros((100, 100), dtype=np.int64)
        for spec in group["selected"]:
            counts, source, api = load_counts(manifest, spec, documents[spec["run_id"]], api, offline, refresh)
            pooled += counts
            group["sources"].append(source)
            loaded += 1
            print(f"[{loaded}/{selected_count}] {spec['run_id']}: pooled zero-reward seed {spec['seed']}", flush=True)
        if pooled.sum() != STEP * len(group["selected"]):
            raise ValueError("Pooled visit count is inconsistent with the selected seeds")
        group["counts"] = pooled


def plot_heatmaps(directory, manifest, groups, vmax=10.0, no_show=False):
    import matplotlib
    if no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(5, 3, figsize=(13.5, 20.5), layout="constrained")
    for row, model in enumerate(MODELS):
        for column, mode in enumerate(MODES):
            ax = axes[row, column]
            group = groups[model, mode]
            n = len(group["selected"])
            ax.set_title(f"{mode}\nZero reward: {n}/6 seeds", fontsize=10)
            if n:
                ax.imshow(group["counts"], origin="lower", extent=(0, 100, 0, 100), cmap="hot",
                          vmin=0, vmax=vmax, interpolation="nearest")
                if mode != "drift_random":
                    targets = np.asarray(manifest["fixed_targets"], dtype=float) + .5
                    ax.scatter(targets[:, 0], targets[:, 1], marker="x", s=22, c="#00d5ff", linewidths=1)
            else:
                ax.set_facecolor("#eeeeee")
                ax.text(50, 50, "No zero-reward seeds", ha="center", va="center", fontsize=10)
            ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal", xticks=[0, 50, 100], yticks=[0, 50, 100])
            ax.tick_params(labelsize=8)
            if column == 0:
                ax.set_ylabel(LABELS[model], fontsize=10)
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap="hot"), ax=axes,
                       shrink=.6, ticks=[0, vmax / 2, vmax], extend="max")
    bar.ax.set_yticklabels(["0", f"{vmax / 2:g}", f">={vmax:g}"])
    bar.set_label("Pooled visits per 1x1 cell (sum over selected seeds)")
    fig.suptitle("Custom v3 refine (SAlpha): zero-reward seeds at 150k steps\n"
                 "Each heatmap sums every seed with final total reward = 0", fontsize=14)
    fig.supxlabel("x — cyan crosses: shared fixed targets in steady/drift_fixed", fontsize=10)
    fig.supylabel("y")
    filename = f"{PROTOCOL}_zero_reward_seeds_heatmaps_150k_5x3.png"
    fig.savefig(directory / filename, dpi=240)
    if not no_show:
        plt.show()
    plt.close(fig)
    return filename


def export_report(directory, manifest, documents, groups, figure, vmax, created_at):
    run_rows, group_rows, arrays, selection = [], [], {}, {}
    for model in MODELS:
        for mode in MODES:
            group = groups[model, mode]
            selected = {r["run_id"] for r in group["selected"]}
            n = len(selected)
            counts = group["counts"]
            key = f"{model}__{mode}"
            selection[key] = {"selected_run_ids": sorted(selected), "selected_seeds": [r["seed"] for r in group["selected"]],
                              "n_selected": n, "artifact_sources": group["sources"]}
            if counts is not None:
                arrays[key] = counts
            group_rows.append({"model": model, "mode": mode, "zero_reward_seeds": n, "positive_reward_seeds": 6 - n,
                               "included_seeds": ",".join(str(r["seed"]) for r in group["selected"]),
                               "pooled_total_visits": int(counts.sum()) if n else None,
                               "pooled_unique_cells": int(np.count_nonzero(counts)) if n else None})
            for spec in group["specs"]:
                document = documents[spec["run_id"]]
                final = next(r for r in document["history"] if r["step"] == STEP)
                run_rows.append({"run_id": spec["run_id"], "wandb_id": document["wandb_id"], "model": model,
                                 "mode": mode, "seed": spec["seed"], "step": STEP, "total_reward": final["reward"],
                                 "visited_cells": final["coverage"], "included": spec["run_id"] in selected})
    for filename, rows in (("runs.csv", run_rows), ("groups.csv", group_rows)):
        with (directory / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(directory / "pooled_heatmaps_150k.npz", **arrays)
    metadata = {"protocol": PROTOCOL, "protocol_revision": manifest["protocol_revision"],
                "created_at_utc": created_at, "project": PROJECT, "base_url": BASE_URL, "step": STEP,
                "selection_rule": "Final train/total_reward at step 150000 == 0; all six seeds checked per model/mode",
                "aggregation": "Cellwise sum of visit histograms; no averaging or best-seed selection",
                "action_processing": manifest["action_processing"],
                "color_scale": {"type": "linear", "vmin": 0, "vmax": vmax, "shared_across_panels": True},
                "figure": figure, "groups": selection,
                "manifest_sha256": file_hash(ROOT / "experiments" / f"{PROTOCOL}.json"),
                "script_sha256": file_hash(Path(__file__))}
    (directory / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    text = ("# Custom v3 refine (SAlpha): zero-reward seed heatmaps at 150k\n\n"
            "Five model rows and three mode columns. Every one of the six seeds is checked using its exact final cumulative reward. "
            "Only seeds with total_reward == 0 are pooled. A seed with reward > 0 is excluded even if it earned just one point.\n\n"
            "Each panel sums 1x1-cell visit counts from actions 1–150,000 of every selected seed. "
            "These are raw pooled counts, not averages; panels with more selected seeds contain proportionally more total visits. "
            "All panels share the same color scale. Values at or above the colorbar maximum saturate. "
            "An empty eligible group is labelled explicitly and is not presented as zero visitation.\n\n"
            "Cyan crosses mark the common fixed target cells in steady/drift_fixed. "
            "In drift_random the target locations differ between seeds. "
            "The heatmap covers all door phases; pooled drift trajectories do not share one fixed door layout.\n\n"
            f"![Pooled zero-reward seed heatmaps]({figure})\n\n"
            "runs.csv records all 90 seeds, including their rewards and inclusion flags. "
            "groups.csv records selected seed counts and pooled coverage. "
            "pooled_heatmaps_150k.npz stores the exact summed matrices; absent keys indicate empty eligible groups. "
            "report.json records W&B run IDs, artifact identities, file hashes and the pooling rule.\n")
    (directory / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Custom v3 refine SAlpha: pool zero-reward seeds into fifteen heatmaps at 150k steps.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--refresh", action="store_true", help="Refresh both scalar histories and selected visit artifacts")
    source.add_argument("--offline", action="store_true", help="Use complete cached histories and visit data only")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--vmax", type=float, default=10, help="Shared color scale maximum; default 10 pooled visits")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.vmax) or args.vmax <= 0:
        parser.error("--vmax must be finite and positive")
    if args.tag and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag) or len(args.tag) > 80):
        parser.error("--tag must be up to 80 letters, digits, underscores, dots or hyphens")
    manifest = curves.load_manifest()
    api = None if args.offline else get_api()
    try:
        documents, api = curves.load_histories(manifest, args.refresh, args.offline, api)
        groups = select_zero_reward(manifest, documents)
        pool_heatmaps(groups, manifest, documents, api, args.offline, args.refresh)
    except (curves.MissingHistoriesError, FileNotFoundError, ValueError) as error:
        parser.exit(1, str(error) + "\n")
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S_%fZ") + (f"_{args.tag}" if args.tag else "")
    directory = args.reports_dir / PROTOCOL / "zero_reward_heatmaps" / stamp
    directory.mkdir(parents=True, exist_ok=False)
    figure = plot_heatmaps(directory, manifest, groups, args.vmax, args.no_show)
    export_report(directory, manifest, documents, groups, figure, args.vmax, now.isoformat())
    print(f"Saved report: {directory}", flush=True)


if __name__ == "__main__":
    main()
