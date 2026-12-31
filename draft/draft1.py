import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import os
import wandb

API_KEY = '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'
BASE_URL = "https://api.forge.coreweave.com"
PROJECT = "datndteam/DAC_AES"

def get_api():
    import wandb

    key = (os.environ.get("WANDB_API_KEY") or API_KEY).strip()
    if not key:
        raise RuntimeError("Set API_KEY in draft/draft1.py or WANDB_API_KEY")
    return wandb.Api(api_key=key, overrides={"base_url": BASE_URL}, timeout=60)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "maze_custom_v4"
CACHE = ROOT / "results/wandb_cache/maze_custom_v4"
OUT = ROOT / "reports/maze_custom_v4"
MODELS = ("sac", "dac")
MODES = ("steady", "drift_fixed")
SEEDS = tuple(range(42, 52))
COLORS = {"sac": "#277da8", "dac": "#da7437"}
LABELS = {"sac": "SAC v2", "dac": "DAC"}
FILES = ("run.json", "summary.json", "coverage.jsonl", "episodes.jsonl", "events.jsonl", "visited_cells.npy")
LOCAL = threading.local()


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def matches(config, spec):
    e, m, v, tr = (config.get(k, {}) for k in ("env", "mode", "variant", "training"))
    return (config.get("seed") == spec["seed"] and m.get("name") == spec["mode"]
            and v.get("name") == spec["model"] and tr.get("total_steps") == 150000
            and e.get("_target_", "").endswith(".MazeCustomV5" if PROTOCOL == "maze_custom_v5" else ".MazeCustomV4") and e.get("protocol_revision") == 1
            and e.get("door_drift") == spec["door_drift"] and e.get("target_mode") == "fixed"
            and e.get("fixed_targets") == [[75, 25], [25, 75]] and e.get("episode_length") == (5000 if PROTOCOL == "maze_custom_v5" else None)
            and e.get("drift_interval") == [400, 800] and e.get("door_min_jump") == 14
            and e.get("door_history") == 3 and e.get("wall_backoff") == 1e-4
            and tr.get("action_processing_method") == "salpha" and tr.get("action_processing_version") == 7
            and v.get("agent", {}).get("_target_", "").endswith(".SACRefine" if spec["model"] == "sac" else ".DACRefine")
            and (spec["model"] != "dac" or (v["agent"].get("mix_weight") == .5 and v["agent"].get("temperature") == 1)))


def refresh_index(manifest):
    api = get_api()
    remote = api.runs(PROJECT, filters={"displayName": {"$in": [s["run_id"] for s in manifest["runs"]]}},
                      per_page=100, order="-created_at")
    records = [{"wandb_id": r.id, "run_id": r.name, "state": r.state, "group": r.group,
                "created_at": r.created_at, "step": r.summary.get("env_step"),
                "reward": r.summary.get("train/total_reward"),
                "coverage": r.summary.get("exploration/visited_cells"), "config": dict(r.config)} for r in remote]
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "run_index.json").write_text(json.dumps(records, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    return records


def fetch_one(spec, record):
    directory = CACHE / "artifacts" / record["wandb_id"]
    identity_path = directory / "artifact_source.json"
    if identity_path.exists() and all((directory / f).exists() for f in FILES):
        meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if meta.get("wandb_run_id") == record["wandb_id"] and matches(meta["config"], spec):
            return spec["run_id"], "cache"
    if not hasattr(LOCAL, "api"):
        LOCAL.api = get_api()
    run = LOCAL.api.run(f"{PROJECT}/{record['wandb_id']}")
    expected = f"{PROJECT}/{run.id}-results"
    artifacts = [a for a in run.logged_artifacts() if a.type == "maze-results" and not a.is_link
                 and a.source_qualified_name.rsplit(":", 1)[0] == expected]
    if not artifacts:
        raise ValueError(f"{run.name}: no run-owned maze-results artifact")
    artifact = max(artifacts, key=lambda a: int(a.source_version.removeprefix("v")))
    absent = set(FILES) - set(artifact.manifest.entries)
    if absent:
        raise ValueError(f"{run.name}: missing files {sorted(absent)}")
    directory.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        for attempt in range(3):
            try:
                artifact.get_entry(filename).download(root=str(directory))
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    source = {"wandb_id": run.id, "artifact_id": artifact.id,
              "artifact_name": artifact.source_qualified_name}
    identity_path.write_text(json.dumps(source, indent=2)+"\n", encoding="utf-8")
    return spec["run_id"], "downloaded"


def fetch(manifest, refresh=False, offline=False):
    index_path = CACHE / "run_index.json"
    records = (refresh_index(manifest) if refresh or not index_path.exists()
               else json.loads(index_path.read_text(encoding="utf-8")))
    indexed = {}
    for r in records:
        indexed.setdefault(r["run_id"], []).append(r)
    selected = {}
    for spec in manifest["runs"]:
        candidates = [r for r in indexed.get(spec["run_id"], []) if r["state"] == "finished"
                      and r["step"] == 150000 and matches(r["config"], spec)
                      and r["group"] == f"{PROTOCOL}_{spec['mode']}"]
        if len(candidates) != 1:
            raise ValueError(f"{spec['run_id']}: expected one complete matching run, found {len(candidates)}")
        selected[spec["run_id"]] = candidates[0]
    assert len(selected) == 40 and len({r["wandb_id"] for r in selected.values()}) == 40
    if not offline:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch_one, spec, selected[spec["run_id"]]) for spec in manifest["runs"]]
            for i, future in enumerate(as_completed(futures), 1):
                name, source = future.result()
                print(f"[{i}/40] {name}: {source}", flush=True)
    return selected


def room_ids(cells):
    x, y = cells % 100, cells // 100
    inside = ((x < 48) | (x >= 53)) & ((y < 48) | (y >= 53))
    room = np.full(len(cells), -1, dtype=np.int8)
    room[inside] = (x[inside] >= 53).astype(int) + 2 * (y[inside] >= 53)
    return room


def wall_mask(layout):
    mask = np.zeros((100, 100), dtype=bool)
    mask[:, 48:53] = True
    mask[48:53, :] = True
    for low, high in layout["vertical"]:
        mask[low:high, 48:53] = False
    for low, high in layout["horizontal"]:
        mask[48:53, low:high] = False
    return mask


def load_and_validate(spec, record):
    folder = CACHE / "artifacts" / record["wandb_id"]
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert meta["wandb_run_id"] == record["wandb_id"] and matches(meta["config"], spec)
    assert summary["total_steps"] == 150000
    cells = np.load(folder / "visited_cells.npy", allow_pickle=False).astype(np.int32)
    assert cells.shape == (150000,) and ((0 <= cells) & (cells < 10000)).all()
    logs = read_jsonl(folder / "coverage.jsonl")
    events = read_jsonl(folder / "events.jsonl")
    episodes = read_jsonl(folder / "episodes.jsonl")
    for row in logs:
        assert all(np.isfinite(v) for v in row.values() if isinstance(v, (float, int)))
    steps = np.array([r["step"] for r in logs], dtype=int)
    assert steps[-1] == 150000 and np.all(np.diff(steps) > 0)
    novelty = np.zeros(150000, dtype=np.int32)
    novelty[np.unique(cells, return_index=True)[1]] = 1
    cumulative = novelty.cumsum()
    assert np.array_equal(cumulative[steps - 1], [r["visited_cells"] for r in logs])
    assert cumulative[-1] == summary["visited_cells"] == record["coverage"]
    hits = [e for e in events if e["event"] == "target_hit"]
    hit_steps = np.array([e["step"] for e in hits], dtype=int)
    assert len(hits) == summary["total_reward"] == record["reward"]
    assert np.array_equal(np.searchsorted(hit_steps, steps, side="right"), [r["total_reward"] for r in logs])
    ends = [e for e in episodes if e["event"] == "end"]
    reset_steps = np.array([e["step"] for e in ends], dtype=int)
    assert len(ends) == summary["completed_episodes"]
    if PROTOCOL == "maze_custom_v5":
        timeouts = [e for e in events if e["event"] == "episode_timeout"]
        assert len(ends) == len(hits)+len(timeouts)
        assert np.array_equal(reset_steps, np.sort(np.r_[hit_steps,[e["step"] for e in timeouts]]))
        previous = 0
        for end in ends:
            assert end["length"] == end["step"]-previous and 1 <= end["length"] <= 5000
            assert end["episode_return"] == int(end["step"] in hit_steps)
            if not end["episode_return"]:
                assert end["length"] == 5000
            previous = end["step"]
        starts = [e["step"] for e in episodes if e["event"] == "start"]
        assert starts == [0]+[int(t) for t in reset_steps if t < 150000]
        assert all(e["episode_steps"] == 5000 for e in timeouts)
    else:
        assert len(ends) == len(hits)
        assert all(e["episode_return"] == 1 for e in ends)
    assert episodes[0]["step"] == 0 and episodes[0]["target_cells"] == [[75, 25], [25, 75]]
    for hit in hits:
        assert cells[hit["step"] - 1] == (2575 if hit["target"] == 0 else 7525)
    initial = episodes[0]["door_openings"]
    assert initial == {"vertical": [[17, 23], [77, 83]], "horizontal": [[17, 23], [77, 83]]}
    changes = [e for e in events if e["event"] == "door_change"]
    crossings = [e for e in events if e["event"] == "room_crossing"]
    deferred = [e for e in events if e["event"] == "door_change_deferred"]
    assert bool(changes) == spec["door_drift"]
    layouts = [initial] + [e["door_openings"] for e in changes]
    boundaries = [0] + [e["step"] - 1 for e in changes] + [150000]
    assert len(summary["phases"]) == len(layouts)
    previous_starts = np.array([17, 77, 17, 77])
    histories = [[int(v)] for v in previous_starts]
    delays = []
    for phase, (layout, lo, hi) in enumerate(zip(layouts, boundaries, boundaries[1:])):
        part = cells[lo:hi]
        assert not wall_mask(layout)[part // 100, part % 100].any(), (spec["run_id"], phase, "visits in walls")
        phase_summary = summary["phases"][phase]
        assert phase_summary["start"] == lo and phase_summary["stop"] == hi
        assert phase_summary["visited_cells"] == len(np.unique(part))
        phase_cross = [e["step"] - lo for e in crossings if e["phase"] == phase]
        assert phase_summary["first_crossing_steps"] == (min(phase_cross) if phase_cross else None)
        if not phase:
            continue
        event = changes[phase - 1]
        assert event["phase"] == phase and event.get("door_projection") is None
        gap = int(np.random.default_rng(np.random.SeedSequence([spec["seed"], phase - 1, 1298])).integers(400, 801))
        assert event["scheduled_step"] == boundaries[phase - 1] + gap + 1
        assert event["step"] - event["scheduled_step"] == event["delay_steps"] >= 0
        delays.append(event["delay_steps"])
        pairs = layout["vertical"] + layout["horizontal"]
        starts = np.array([p[0] for p in pairs])
        assert all(b - a == 6 for a, b in pairs)
        assert (np.abs(starts - previous_starts) >= 14).all()
        for door, start in enumerate(starts):
            choices = np.array([3, 10, 17, 24, 31, 38]) + (53 if door % 2 else 0)
            choices = choices[(np.abs(choices - previous_starts[door]) >= 14)
                              & ~np.isin(choices, histories[door][-3:])]
            expected = np.random.default_rng(np.random.SeedSequence([spec["seed"], phase, door, 1297])).choice(choices)
            assert start == expected and start not in histories[door][-3:]
            histories[door].append(int(start))
        previous_starts = starts
    phase_at_logs = np.searchsorted([e["step"] for e in changes], steps, side="right")
    assert np.array_equal(phase_at_logs, [r["phase"] for r in logs])
    rooms = room_ids(cells)
    valid = np.flatnonzero(rooms >= 0)
    switched = np.flatnonzero(rooms[valid[1:]] != rooms[valid[:-1]]) + 1
    actual_crossings = []
    for k in switched:
        prev, cur = int(valid[k - 1] + 1), int(valid[k] + 1)
        if np.searchsorted(reset_steps, cur) > np.searchsorted(reset_steps, prev):
            continue
        actual_crossings.append((cur, int(rooms[prev - 1]), int(rooms[cur - 1])))
    assert actual_crossings == [(e["step"], e["from_room"], e["to_room"]) for e in crossings]
    for crossing in crossings:
        assert crossing["steps_since_drift"] == crossing["step"] - boundaries[crossing["phase"]]
    for event in deferred:
        assert event["step"] == event["scheduled_step"]
        x, y = event["position"]
        assert 48 <= x <= 53 or 48 <= y <= 53
    pending = [e for e in deferred if e["phase"] == len(changes)]
    assert len(pending) <= 1
    if pending:
        delays.append(150001 - pending[0]["scheduled_step"])
    assert len(deferred) == sum(e["delay_steps"] > 0 for e in changes) + len(pending)
    first_room = crossings[0]["step"] if crossings else None
    first_reward = int(hit_steps[0]) if len(hit_steps) else None
    stop = first_room or 150000
    x, y = cells[:stop] % 100, cells[:stop] // 100
    start_room = (x < 48) & (y < 48)
    searched = len(np.unique(y[start_room & (x >= 43)])) + len(np.unique(x[start_room & (y >= 43)]))
    eligible = (x >= 43) | (y >= 43)
    metric = {**spec, "wandb_id": record["wandb_id"], "first_room": first_room, "first_reward": first_reward,
              "reward": len(hits), "coverage": int(cumulative[-1]), "wall_positions": searched,
              "pre_passage_wall_fraction": float(np.mean(eligible & start_room)),
              "door_changes": len(changes), "max_delay": max(delays, default=0),
              "pending_drift": bool(pending), "passage_fraction": float(np.mean(rooms < 0)),
              "phase_crossings": len({e["phase"] for e in crossings}), "crossings": len(crossings)}
    gate = rooms[:stop] < 0
    edges = np.flatnonzero(np.diff(np.r_[False, gate, False]))
    lengths = edges[1::2] - edges[::2]
    metric["first_gate"] = int(np.flatnonzero(gate)[0]+1) if gate.any() else None
    metric["max_gate_bout_before_passage"] = int(lengths.max()) if len(lengths) else 0
    doc = {"cache_version": 4, "protocol": PROTOCOL, **record, **spec,
           "history": [{"step": r["step"], "reward": r["total_reward"], "coverage": r["visited_cells"],
                        "phase_cells": r["phase_cells"]} for r in logs]}
    (CACHE / f"{spec['run_id']}.json").write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    return {"metric": metric, "cells": cells, "rooms": rooms, "logs": logs, "events": events,
            "changes": changes, "crossings": crossings, "deferred": deferred, "delays": delays,
            "meta": meta, "summary": summary, "cumulative": cumulative}


def analyse(manifest, records, plot=True):
    runs = {}
    for spec in manifest["runs"]:
        run = load_and_validate(spec, records[spec["run_id"]])
        runs[spec["model"], spec["mode"], spec["seed"]] = run
    sources = Counter(hashlib.sha256(json.dumps(r["meta"]["source_sha256"], sort_keys=True).encode()).hexdigest()
                      for r in runs.values())
    print("PASS all 40 artifacts: complete visits, finite losses, rewards, resets, room crossings, geometry and actual drift timing", flush=True)
    print("SOURCE_GROUPS", dict(sources), flush=True)
    for model in MODELS:
        for mode in MODES:
            group = [runs[model, mode, seed]["metric"] for seed in SEEDS]
            passed = [r["first_room"] for r in group if r["first_room"] is not None]
            rewarded = [r["first_reward"] for r in group if r["first_reward"] is not None]
            print("GROUP", model, mode, "reward_runs", len(rewarded), "reward_mean", np.mean([r["reward"] for r in group]),
                  "coverage_mean", np.mean([r["coverage"] for r in group]), "coverage_sd", np.std([r["coverage"] for r in group], ddof=1),
                  "passed", len(passed), "first_room_median_success", np.median(passed) if passed else None,
                  "first_reward_median_success", np.median(rewarded) if rewarded else None,
                  "wall_positions_mean", np.mean([r["wall_positions"] for r in group]),
                  "max_delay", max(r["max_delay"] for r in group), "pending", sum(r["pending_drift"] for r in group), flush=True)
            for r in group:
                print("RUN", r["run_id"], r["seed"], "first_room", r["first_room"], "first_reward", r["first_reward"],
                      "reward", r["reward"], "coverage", r["coverage"], "search", r["wall_positions"],
                      "changes", r["door_changes"], "max_delay", r["max_delay"], flush=True)
        paired = [(runs[model,"steady",s]["metric"], runs[model,"drift_fixed",s]["metric"]) for s in SEEDS
                  if runs[model,"steady",s]["metric"]["first_room"] is not None
                  and runs[model,"drift_fixed",s]["metric"]["first_room"] is not None]
        print("PAIRED", model, "both_passed", len(paired),
              "drift_faster", sum(b["first_room"] < a["first_room"] for a,b in paired),
              "drift_slower", sum(b["first_room"] > a["first_room"] for a,b in paired),
              "same", sum(b["first_room"] == a["first_room"] for a,b in paired),
              "wall_positions_steady", np.mean([a["wall_positions"] for a,b in paired]),
              "wall_positions_drift", np.mean([b["wall_positions"] for a,b in paired]), flush=True)
    if plot:
        make_plots(runs)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)
    print("SAVED", OUT / name, flush=True)


def style(ax):
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def learning_curves(runs):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey="row")
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12, hspace=.31, wspace=.17)
    fig.suptitle(f"Maze {PROTOCOL.rsplit('_',1)[-1]} / Reward và khám phá, mean ± SD của 10 seed", fontsize=17, weight="bold", x=.035, ha="left", y=.97)
    maxima = [0., 0.]
    for col, mode in enumerate(MODES):
        for model in MODELS:
            group = [runs[model, mode, seed] for seed in SEEDS]
            x = np.array([r["step"] for r in group[0]["logs"]]) / 1000
            n = sum(r["metric"]["reward"] > 0 for r in group)
            for row, field in enumerate(("total_reward", "visited_cells")):
                values = np.array([[entry[field] for entry in r["logs"]] for r in group])
                assert all(np.array_equal(x, np.array([e["step"] for e in r["logs"]])/1000) for r in group)
                mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                maxima[row] = max(maxima[row], float(np.max(mean+sd)))
                ax = axes[row, col]
                ax.plot(x, mean, color=COLORS[model], lw=2, label=f"{LABELS[model]} ({n}/10 seed có reward)" if row == 0 else f"{LABELS[model]} (10 seed)")
                ax.fill_between(x, np.maximum(0, mean-sd), mean+sd, color=COLORS[model], alpha=.15)
        axes[0, col].set_title(mode, fontsize=13, weight="bold")
        for row in range(2):
            ax = axes[row, col]
            style(ax)
            ax.set_ylim(bottom=0)
            ax.set_xlim(0, 150)
            ax.legend(frameon=False, fontsize=9, loc="upper left")
        axes[1, col].set_xlabel("Bước môi trường (nghìn)")
    axes[0, 0].set_ylabel("Reward tích lũy")
    axes[1, 0].set_ylabel("Ô unique tích lũy")
    for row in range(2):
        axes[row,0].set_ylim(0, maxima[row]*1.08)
    fig.text(.035, .035, "Cùng ngân sách 150k bước, giữ đủ 10 seed mỗi nhóm. Biên mờ là sample SD, không phải khoảng tin cậy.", fontsize=10)
    save(fig, "learning_curves_mean_std.png")


def event_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.78, bottom=.18, wspace=.15)
    fig.suptitle("Maze v4 / Bao nhiêu seed đã qua phòng và tìm được reward?", x=.035, y=.97, ha="left", fontsize=17, weight="bold")
    for ax, field, title in zip(axes, ("first_room", "first_reward"), ("Lần đầu vào phòng khác phòng start", "Lần đầu ăn target")):
        for model in MODELS:
            for mode in MODES:
                values = sorted(runs[model, mode, seed]["metric"][field] for seed in SEEDS
                                if runs[model, mode, seed]["metric"][field] is not None)
                x = np.r_[500, values, 150000] / 1000
                y = np.r_[0, np.arange(1, len(values)+1)/10, len(values)/10] * 100
                ax.step(x, y, where="post", color=COLORS[model], ls="-" if mode == "steady" else "--", lw=2,
                        label=f"{LABELS[model]} / {mode}: {len(values)}/10")
        ax.set_xscale("log")
        ax.set_xlim(.5, 150)
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 150], ["1", "2", "5", "10", "20", "50", "100", "150"])
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("Bước môi trường (nghìn; thang log)")
        ax.set_title(title, fontsize=12)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        style(ax)
    axes[0].set_ylabel("Seed đã đạt mốc (%)")
    fig.text(.035, .05, "Mỗi đường dùng đủ 10 seed. Seed chưa đạt mốc không được gán thời gian 150k để tính trung bình.", fontsize=10)
    save(fig, "first_passage_and_first_reward.png")


def passage_by_seed(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.98, top=.8, bottom=.14, wspace=.12)
    fig.suptitle("Maze v4 / Drift làm từng seed qua phòng sớm hơn hay muộn hơn?", x=.035, y=.97, ha="left", fontsize=16, weight="bold")
    for ax, model in zip(axes, MODELS):
        for i, seed in enumerate(SEEDS):
            values = [runs[model, mode, seed]["metric"]["first_room"] for mode in MODES]
            if all(v is not None for v in values):
                ax.plot(np.array(values)/1000, [i-.13, i+.13], color="#b5bdc5", lw=1)
            for j, (mode, value) in enumerate(zip(MODES, values)):
                y = i + (-.13 if j == 0 else .13)
                if value is None:
                    ax.scatter(175, y, marker="x", s=35, color=COLORS[model])
                else:
                    ax.scatter(value/1000, y, marker="o" if j == 0 else "^", s=40, color=COLORS[model],
                               facecolors="white" if j == 0 else COLORS[model], zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(.8, 225)
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 175], ["1", "2", "5", "10", "20", "50", "100", "Chưa qua"])
        ax.axvline(150, color="#b5bdc5", lw=.8, ls=":")
        ax.set_yticks(range(10), [str(s) for s in SEEDS])
        ax.set_title(LABELS[model], color=COLORS[model], fontsize=13, weight="bold")
        ax.grid(axis="y", alpha=.15)
        ax.set_xlabel("Bước qua phòng đầu (nghìn; thang log)")
    axes[0].set_ylabel("Seed")
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color="#34495e", marker="o", markerfacecolor="white", ls="", label="steady"),
                        Line2D([], [], color="#34495e", marker="^", ls="", label="drift_fixed"),
                        Line2D([], [], color="#34495e", marker="x", ls="", label="Chưa qua sau 150k")],
               loc="upper center", bbox_to_anchor=(.5, .895), ncol=3, frameon=False)
    fig.text(.035, .035, "Dấu × nằm ở vùng nhãn riêng, không phải một thời điểm qua phòng. Nối các kết quả cùng seed khi cả hai mode đều qua được.", fontsize=9)
    save(fig, "first_passage_by_seed.png")


def heatmaps(runs, start_step=145000, stop_step=150000):
    assert 0 <= start_step < stop_step <= 150000
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"{start_step//1000}k_{stop_step//1000}k"
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.subplots_adjust(left=.065, right=.87, top=.89, bottom=.09, hspace=.23, wspace=.15)
    fig.suptitle(f"Maze {PROTOCOL.rsplit('_',1)[-1]} / Heatmap {start_step//1000}k–{stop_step//1000}k, đủ 10 seed mỗi nhóm", x=.035, y=.97, ha="left", fontsize=15, weight="bold")
    arrays = {}
    cmap = plt.get_cmap("hot").copy()
    cmap.set_bad("#050505")
    for row, model in enumerate(MODELS):
        for col, mode in enumerate(MODES):
            counts = sum((np.bincount(runs[model, mode, seed]["cells"][start_step:stop_step], minlength=10000).reshape(100, 100) for seed in SEEDS),
                         np.zeros((100, 100), dtype=np.int64))
            assert counts.sum() == len(SEEDS)*(stop_step-start_step)
            arrays[f"{model}__{mode}"] = counts
            average = counts/len(SEEDS)
            ax = axes[row, col]
            im = ax.imshow(np.ma.masked_where(average == 0, average), origin="lower", extent=(0, 100, 0, 100),
                           cmap=cmap, norm=LogNorm(vmin=.1, vmax=10), interpolation="nearest")
            if mode == "steady":
                mask = wall_mask({"vertical": [[17,23],[77,83]], "horizontal": [[17,23],[77,83]]})
                ax.imshow(np.ma.masked_where(~mask, np.ones_like(mask)), origin="lower", extent=(0,100,0,100),
                          cmap=matplotlib.colors.ListedColormap(["#a6afb5"]), interpolation="nearest")
            else:
                ax.add_patch(Rectangle((48,0),5,100,fill=False,ec="#7d8990",ls=":",lw=.6))
                ax.add_patch(Rectangle((0,48),100,5,fill=False,ec="#7d8990",ls=":",lw=.6))
            ax.scatter([75.5,25.5],[25.5,75.5],marker="x",s=40,c="#00d7ef",lw=1.3)
            ax.scatter([.5],[.5],marker="o",s=20,c="#45c183")
            n = sum(any(e["event"] == "target_hit" and start_step < e["step"] <= stop_step
                        for e in runs[model,mode,s]["events"]) for s in SEEDS)
            ax.set_title(f"{LABELS[model]} / {mode}\n{n}/10 seed có reward trong đoạn",fontsize=10)
            ax.set_xticks([0,50,100]);ax.set_yticks([0,50,100])
    cax = fig.add_axes([.9,.2,.02,.58])
    fig.colorbar(im,cax=cax,label="Lượt ghé ô trung bình mỗi seed (log, bão hòa ở 10)")
    fig.text(.035,.03,"Dấu ×: target. Chấm xanh: start. Drift chỉ vẽ đường viền vách vì vị trí cửa thay đổi theo thời gian.",fontsize=9)
    np.savez_compressed(OUT/f"pooled_heatmaps_{suffix}.npz",start_step=start_step,stop_step=stop_step,**arrays)
    save(fig,f"all_10_seeds_heatmaps_{suffix}.png")


def spread(ax, runs, field, multiplier=1):
    for i,(model,mode) in enumerate((m,d) for m in MODELS for d in MODES):
        values=np.array([runs[model,mode,s]["metric"][field]*multiplier for s in SEEDS])
        mean,sd=values.mean(),values.std(ddof=1)
        ax.bar(i,mean,width=.55,color=COLORS[model],alpha=.45 if mode=="steady" else .9,zorder=2)
        ax.errorbar(i,mean,yerr=sd,fmt="none",ecolor="#425466",capsize=4,lw=1,zorder=3)
        ax.scatter(i+np.linspace(-.16,.16,10),values,s=22,color=COLORS[model],edgecolors="white",zorder=4)
        for offset,value,seed in zip(np.linspace(-.16,.16,10),values,SEEDS):
            if field != "max_gate_bout_before_passage" or value > .2:
                ax.annotate(str(seed),(i+offset,value),xytext=(3,3),textcoords="offset points",fontsize=7)
    ax.set_xticks(range(4),[f"{LABELS[m]}\n{d}" for m in MODELS for d in MODES],fontsize=9)
    ax.set_ylim(bottom=0)
    ax.margins(y=.18)
    style(ax)


def wall_search(runs):
    fig,axes=plt.subplots(1,3,figsize=(16,5.8))
    fig.subplots_adjust(left=.065,right=.98,top=.75,bottom=.23,wspace=.32)
    fig.suptitle("Maze v4 / Agent có dò rộng dọc vách trước khi sang phòng?",x=.035,y=.97,ha="left",fontsize=17,weight="bold")
    for ax,field,title,label,mult in zip(axes,("wall_positions","pre_passage_wall_fraction","max_gate_bout_before_passage"),
        ("Vị trí dọc hai vách đã ghé","Thời gian gần hai vách phía start","Lần ở liên tục trong khe lâu nhất"),
        ("Số vị trí khác nhau (tối đa 96)","Tỷ lệ bước (%)","Bước (nghìn)"),(1,100,.001)):
        spread(ax,runs,field,mult)
        ax.set_title(title,fontsize=11)
        ax.set_ylabel(label)
    fig.text(.035,.10,"Mỗi seed tính từ đầu run tới lần qua phòng đầu; chưa qua thì tính hết 150k. Chấm và số nhỏ: từng seed. Cột/vạch: mean ± sample SD.",fontsize=9)
    fig.text(.035,.045,"Gần vách: dải 5 ô phía trong phòng start. Vị trí dọc hai vách được cộng dồn qua mọi lần drift trước mốc dừng.",fontsize=9)
    save(fig,"wall_search_before_first_passage.png")


def drift_deferrals(runs):
    fig,axes=plt.subplots(2,2,figsize=(14,8.4))
    fig.subplots_adjust(left=.085,right=.98,top=.82,bottom=.13,hspace=.44,wspace=.24)
    fig.suptitle("Maze v4 / Nhịp drift thực tế và những lần hoãn trong khe",x=.035,y=.97,ha="left",fontsize=17,weight="bold")
    fig.text(.035,.905,"Chỉ drift_fixed. Khoảng chờ 400–800 bước tiếp theo bắt đầu sau lần đổi thực tế; agent trong khe sẽ giữ nguyên layout.",fontsize=10)
    for col,model in enumerate(MODELS):
        group=[runs[model,"drift_fixed",s] for s in SEEDS]
        for row,field in enumerate(("door_changes","max_delay")):
            ax=axes[row,col]
            vals=np.array([r["metric"][field] for r in group],dtype=float)/(1000 if row else 1)
            ax.bar(range(10),vals,color=COLORS[model],alpha=.85)
            for i,value in enumerate(vals):
                ax.text(i,value+(.25 if row else 4),f"{value:.2f}" if row else str(int(value)),ha="center",fontsize=8)
            ax.set_xticks(range(10),[str(s) for s in SEEDS])
            ax.set_ylim(0,16 if row else 280)
            ax.set_title(f"{LABELS[model]} / "+("số lần đổi cửa" if row==0 else "lần hoãn dài nhất"),fontsize=12)
            ax.set_ylabel("Số lần" if row==0 else "Số bước hoãn (nghìn)")
            ax.set_xlabel("Seed")
            style(ax)
    fig.text(.035,.035,"Hoãn dài là hành vi đã được ghi trong events.jsonl, không phải lịch 400–800 bị tính sai. Cả 20 runs drift đều kết thúc mà không còn lần hoãn chưa giải quyết.",fontsize=9)
    save(fig,"actual_drift_and_deferrals.png")


def make_plots(runs):
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":"#a4b1bc",
                         "text.color":"#243b4a","axes.labelcolor":"#243b4a","axes.titlecolor":"#243b4a"})
    learning_curves(runs)
    event_curves(runs)
    passage_by_seed(runs)
    heatmaps(runs)
    wall_search(runs)
    drift_deferrals(runs)


def main():
    global PROTOCOL, CACHE, OUT
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--protocol", choices=("maze_custom_v4", "maze_custom_v5"), default="maze_custom_v4")
    parser.add_argument("--basic", action="store_true")
    args = parser.parse_args()
    PROTOCOL = args.protocol
    CACHE = ROOT / "results/wandb_cache" / PROTOCOL
    OUT = ROOT / "reports" / PROTOCOL
    manifest = json.loads((ROOT / f"experiments/{PROTOCOL}.json").read_text(encoding="utf-8"))
    records = fetch(manifest, args.refresh, args.offline)
    print(f"PASS 40 unique finished runs match the {PROTOCOL} manifest", flush=True)
    if args.fetch_only:
        return
    if args.basic or PROTOCOL == "maze_custom_v5":
        runs = {(s["model"],s["mode"],s["seed"]): load_and_validate(s,records[s["run_id"]])
                for s in manifest["runs"]}
        print("PASS 40 complete histories: reward, episode resets, unique visits and drift geometry",flush=True)
        if not args.validate_only:
            OUT.mkdir(parents=True,exist_ok=True)
            plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
            learning_curves(runs)
            for start in (0,130000,145000):
                heatmaps(runs,start_step=start)
        for model in MODELS:
            for mode in MODES:
                group=[runs[model,mode,s]["metric"] for s in SEEDS]
                print("GROUP",model,mode,"reward_seeds",sum(r["reward"]>0 for r in group),
                      "reward_mean",np.mean([r["reward"] for r in group]),
                      "cells_mean",np.mean([r["coverage"] for r in group]),flush=True)
        return
    analyse(manifest, records, plot=not args.validate_only)


if __name__ == "__main__":
    main()
