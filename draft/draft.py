import argparse
import csv
import hashlib
import json
import math
import os
import posixpath
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np


API_KEY = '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'
BASE_URL = "https://api.forge.coreweave.com"
PROJECT = "datndteam/DAC_AES"
ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "DAC_AES Exps.xlsx"
CACHE_DIR = ROOT / "results" / "wandb_cache" / "dac_four_rooms"
REPORTS_ROOT = ROOT / "reports"
METRIC = "exploration/visited_cells"
STEP = 300_000
SEEDS = set(range(42, 72))
MODELS = ("sac", "sac_2018", "dac", "dac_dynamic_beta", "dac_dynamic_alpha", "dac_dynamic_alpha_beta")
LABELS = {"sac": "SAC v2", "sac_2018": "SAC 2018", "dac": "DAC",
          "dac_dynamic_beta": "DAC dynamic beta", "dac_dynamic_alpha": "DAC dynamic alpha",
          "dac_dynamic_alpha_beta": "DAC dynamic alpha+beta"}
COLORS = ("#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b")


def get_api(api_key=None):
    import wandb

    key = (api_key or os.environ.get("WANDB_API_KEY") or API_KEY).strip()
    if not key:
        raise RuntimeError("Set API_KEY in the current draft script or WANDB_API_KEY")
    return wandb.Api(api_key=key, overrides={"base_url": BASE_URL}, timeout=60)


def coverage_value(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not number.is_integer() or not 0 <= number <= 10000:
        return None
    return int(number)


def integer(value):
    if isinstance(value, bool):
        raise ValueError("Expected an integer")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError("Expected an integer")
    return int(number)


def load_specs(workbook=WORKBOOK, sheet_name=None):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with ZipFile(workbook) as archive:
        sheets = ET.fromstring(archive.read("xl/workbook.xml")).findall("s:sheets/s:sheet", ns)
        sheet = sheets[0] if sheet_name is None else next((s for s in sheets if s.get("name") == sheet_name), None)
        if sheet is None:
            raise ValueError(f"Worksheet not found: {sheet_name}")
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in relationships}
        target = targets[sheet.get(f"{{{rel_ns}}}id")]
        filename = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            for item in ET.fromstring(archive.read("xl/sharedStrings.xml")):
                strings.append("".join(t.text or "" for t in item.findall(".//s:t", ns)))
        cells = {}
        for row in ET.fromstring(archive.read(filename)).findall("s:sheetData/s:row", ns):
            for cell in row.findall("s:c", ns):
                address = cell.get("r")
                letters = "".join(c for c in address if c.isalpha())
                column = 0
                for letter in letters:
                    column = column * 26 + ord(letter.upper()) - ord("A") + 1
                row_number = int("".join(c for c in address if c.isdigit()))
                value_node = cell.find("s:v", ns)
                raw = value_node.text if value_node is not None else None
                kind = cell.get("t")
                if kind == "s" and raw is not None:
                    value = strings[int(raw)]
                elif kind == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
                elif kind == "b":
                    value = raw == "1"
                elif raw is not None and kind not in ("str", "e"):
                    value = float(raw)
                else:
                    value = raw
                cells[row_number, column] = value
    headers = sorted(position for position, value in cells.items() if value == "run_id")
    specs = []
    max_row = max(row for row, _ in cells)
    for row, column in headers:
        if [cells.get((row, column + j)) for j in range(4)] != ["run_id", "model", "mode", "seed"]:
            raise ValueError("Expected adjacent run_id/model/mode/seed columns")
        for index in range(row + 1, max_row + 1):
            run_id, model, mode, seed = [cells.get((index, column + j)) for j in range(4)]
            if isinstance(run_id, str) and run_id.startswith("maze_"):
                specs.append({"run_id": run_id, "model": model, "mode": mode, "seed": integer(seed)})
    if len(specs) != 180 or len({r["run_id"] for r in specs}) != 180:
        raise ValueError("Expected exactly 180 distinct runs in the baseline worksheet")
    if Counter(r["model"] for r in specs) != Counter({model: 30 for model in MODELS}):
        raise ValueError("Expected the six baseline models with 30 runs each")
    for model in MODELS:
        if {r["seed"] for r in specs if r["model"] == model} != SEEDS:
            raise ValueError(f"{model}: expected each seed 42–71 exactly once")
    if any(r["mode"] != "steady" for r in specs):
        raise ValueError("The baseline worksheet must contain only steady runs")
    specs.sort(key=lambda r: (MODELS.index(r["model"]), r["seed"]))
    print(f"{sheet.get('name')}: 180 runs, six models, 30 seeds/model, {STEP:,} steps/run", flush=True)
    return specs


def normalize_history(rows, name):
    points = {}
    for row in rows:
        try:
            step = integer(row.get("step"))
        except (TypeError, ValueError, OverflowError):
            continue
        value = coverage_value(row.get("coverage"))
        if 0 <= step <= STEP and value is not None:
            points[step] = value
    if STEP not in points:
        raise ValueError(f"{name}: no logged {METRIC} value at step {STEP}")
    history = [{"step": step, "coverage": value} for step, value in sorted(points.items())]
    if any(a["coverage"] > b["coverage"] for a, b in zip(history, history[1:])):
        raise ValueError(f"{name}: cumulative visited_cells decreases; check the run history")
    return history


def cached_history(spec):
    try:
        document = json.loads((CACHE_DIR / f"{spec['run_id']}.json").read_text(encoding="utf-8"))
        expected = {"version": 3, "base_url": BASE_URL, "project": PROJECT,
                    "metric": METRIC, "required_steps": STEP, "state": "finished", **spec}
        if any(document.get(key) != value for key, value in expected.items()) or not document.get("wandb_id"):
            return None
        document["history"] = normalize_history(document["history"], spec["run_id"])
        return document
    except (OSError, ValueError, KeyError, TypeError):
        return None


def matches_spec(run, spec):
    config = run.config
    variant = config.get("variant", {})
    training = config.get("training", {})
    drift = config.get("drift", {})
    mode = config.get("mode", {})
    env = config.get("env", {})
    return (run.state == "finished" and config.get("seed") == spec["seed"]
            and isinstance(variant, dict) and variant.get("name") == spec["model"]
            and isinstance(training, dict) and training.get("total_steps") == STEP
            and (isinstance(drift, dict) and drift.get("name") == "steady"
                 or isinstance(mode, dict) and mode.get("name") == "steady")
            and not (isinstance(env, dict) and "MazeCustom" in env.get("_target_", "")))


def load_histories(specs, refresh=False, offline=False):
    documents = {}
    for spec in specs:
        cached = None if refresh else cached_history(spec)
        if cached is not None:
            documents[spec["run_id"]] = cached
    missing = {r["run_id"]: r for r in specs if r["run_id"] not in documents}
    print(f"Cached: {len(documents)}/180; missing: {len(missing)}", flush=True)
    if missing and not offline:
        api = get_api()
        runs = api.runs(PROJECT, filters={"displayName": {"$in": list(missing)}, "state": "finished"},
                        order="-created_at", per_page=100)
        for run in runs:
            spec = missing.get(run.name)
            if spec is None or not matches_spec(run, spec):
                continue
            rows = ({"step": r.get("env_step"), "coverage": r.get(METRIC)}
                    for r in run.scan_history(keys=["env_step", METRIC], page_size=1000, use_cache=False))
            try:
                history = normalize_history(rows, run.name)
            except ValueError as error:
                print(f"Skipped {run.name} ({run.id}): {error}", flush=True)
                continue
            document = {"version": 3, "base_url": BASE_URL, "project": PROJECT,
                        "metric": METRIC, "required_steps": STEP, "state": run.state,
                        **spec, "wandb_id": run.id, "group": run.group, "history": history}
            cache = CACHE_DIR / f"{run.name}.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(document, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            documents[run.name] = document
            del missing[run.name]
            print(f"[{len(documents)}/180] {run.name}: {spec['model']}, seed {spec['seed']}, {len(history)} logged points", flush=True)
            if not missing:
                break
    if missing:
        raise RuntimeError("Missing complete histories: " + ", ".join(missing)
                           + ". All 30 seeds per model are required; no partial mean is plotted.")
    return documents


def aggregate(specs, documents):
    series = {r["run_id"]: {p["step"]: p["coverage"] for p in documents[r["run_id"]]["history"]} for r in specs}
    common = set.intersection(*(set(values) for values in series.values()))
    if len(common) < 2 or STEP not in common:
        raise ValueError("Need at least two common logged steps, including 300000, across all 180 runs")
    steps = np.array(sorted(common), dtype=np.int64)
    union = set.union(*(set(values) for values in series.values()))
    print(f"Shared logged steps: {len(steps)}; omitted non-shared steps: {len(union - common)}. No interpolation or smoothing.", flush=True)
    stats = {}
    for model in MODELS:
        runs = [r for r in specs if r["model"] == model]
        if len(runs) != 30 or len({r["seed"] for r in runs}) != 30:
            raise ValueError(f"{model}: expected 30 distinct seeds")
        values = np.array([[series[r["run_id"]][step] for step in steps] for r in runs], dtype=float)
        variance = values.var(axis=0, ddof=1)
        stats[model] = {"mean": values.mean(axis=0), "variance": variance, "std": np.sqrt(variance)}
    return steps, stats


def save_statistics(steps, stats, directory):
    path = directory / "visited_cells_statistics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "step", "n_seeds", "mean", "variance", "std", "mean_minus_std", "mean_plus_std"])
        for model in MODELS:
            for i, step in enumerate(steps):
                mean, variance, std = (stats[model][name][i] for name in ("mean", "variance", "std"))
                writer.writerow([model, int(step), 30, mean, variance, std, mean - std, mean + std])
    print(f"Saved: {path}", flush=True)


def plot(steps, stats, output, no_show=False):
    import matplotlib
    if no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
    for model, color in zip(MODELS, COLORS):
        mean, std = stats[model]["mean"], stats[model]["std"]
        ax.plot(steps, mean, label=LABELS[model], color=color, linewidth=2)
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=.16, linewidth=0)
    ax.set(title="Four-room maze baseline: mean ± 1 SD across 30 seeds per model",
           xlabel="Environment steps", ylabel="Unique visited cells", xlim=(0, STEP), ylim=(0, None))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    ax.grid(axis="y", alpha=.25)
    ax.legend(ncol=2, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}", flush=True)
    if not no_show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot baseline exploration/visited_cells: six means with ±1 SD across 30 seeds each.")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--sheet", help="Defaults to the first worksheet")
    parser.add_argument("--output", type=Path, help="Optional explicit PNG path; otherwise saved inside the report folder")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_ROOT)
    parser.add_argument("--tag", default="", help="Optional label appended to the timestamped report folder")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--refresh", action="store_true", help="Download histories again instead of reusing complete caches")
    source.add_argument("--offline", action="store_true", help="Use existing complete caches only")
    parser.add_argument("--no-show", action="store_true", help="Save the figure without opening a window")
    args = parser.parse_args()
    if args.tag and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag) or len(args.tag) > 80):
        parser.error("--tag must be up to 80 letters, digits, underscores, dots or hyphens")
    specs = load_specs(args.workbook, args.sheet)
    documents = load_histories(specs, args.refresh, args.offline)
    steps, stats = aggregate(specs, documents)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S_%fZ") + (f"_{args.tag}" if args.tag else "")
    directory = args.reports_dir / "dac_four_rooms" / "exploration" / stamp
    directory.mkdir(parents=True, exist_ok=False)
    output = args.output or directory / "dac_four_rooms_visited_cells_mean_std_6models_30seeds.png"
    save_statistics(steps, stats, directory)
    plot(steps, stats, output, args.no_show)
    metadata = {"created_at_utc": now.isoformat(), "protocol": "dac_four_rooms",
                "project": PROJECT, "base_url": BASE_URL, "metric": METRIC,
                "total_steps": STEP, "models": MODELS, "seeds": sorted(SEEDS),
                "band": "mean ± 1 sample standard deviation across 30 seeds", "ddof": 1,
                "shared_steps": steps.tolist(), "figure": str(output.resolve()),
                "workbook_sha256": hashlib.sha256(args.workbook.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "runs": [{key: documents[r["run_id"]][key] for key in ("run_id", "wandb_id", "model", "mode", "seed")} for r in specs]}
    (directory / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report: {directory}", flush=True)


if __name__ == "__main__":
    main()
