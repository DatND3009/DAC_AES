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
EPISODE_LENGTH = None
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
    source=spec.get("source_protocol",PROTOCOL)
    environment={"maze_custom_v4":"MazeCustomV4","maze_custom_v5":"MazeCustomV5","maze_custom_v6":"MazeCustomV6"}[source]
    episode_length=spec.get("episode_length",EPISODE_LENGTH)
    legacy=PROTOCOL=="maze_custom_v6"
    return (config.get("seed") == spec["seed"] and m.get("name") == spec["mode"]
            and v.get("name") == spec["model"] and tr.get("total_steps") == 150000
            and e.get("_target_", "").endswith("."+environment) and e.get("protocol_revision") == (2 if legacy else 1)
            and e.get("door_drift") == spec["door_drift"] and e.get("target_mode") == "fixed"
            and e.get("fixed_targets") == [[75, 25], [25, 75]] and e.get("episode_length") == episode_length
            and e.get("drift_interval") == [400, 800] and e.get("door_min_jump") == 14
            and e.get("door_history") == 3 and e.get("wall_backoff") == 1e-4
            and tr.get("action_processing_method") == ("tanh" if legacy else "salpha") and tr.get("action_processing_version") == (1 if legacy else 7)
            and v.get("agent", {}).get("_target_", "").endswith((".SAC" if spec["model"] == "sac" else ".DAC")+("" if legacy else "Refine"))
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
                      and r["group"] == spec.get("source_group",f"{PROTOCOL}_reset_{EPISODE_LENGTH}_{spec['mode']}" if PROTOCOL!="maze_custom_v4" else f"{PROTOCOL}_{spec['mode']}")]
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
    if PROTOCOL in ("maze_custom_v5","maze_custom_v6"):
        episode_length=spec["episode_length"]
        timeouts = [e for e in events if e["event"] == "episode_timeout"]
        assert len(ends) == len(hits)+len(timeouts)
        assert np.array_equal(reset_steps, np.sort(np.r_[hit_steps,[e["step"] for e in timeouts]]))
        previous = 0
        for end in ends:
            assert end["length"] == end["step"]-previous and 1 <= end["length"] <= episode_length
            assert end["episode_return"] == int(end["step"] in hit_steps)
            if not end["episode_return"]:
                assert end["length"] == episode_length
            previous = end["step"]
        starts = [e["step"] for e in episodes if e["event"] == "start"]
        assert starts == [0]+[int(t) for t in reset_steps if t < 150000]
        assert all(e["episode_steps"] == episode_length for e in timeouts)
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
        if PROTOCOL!="maze_custom_v6":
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
    if PROTOCOL!="maze_custom_v6":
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


def maze_label():
    return f"Maze {PROTOCOL.rsplit('_',1)[-1]}"+(f" / reset {EPISODE_LENGTH//1000}k" if EPISODE_LENGTH else "")


def style(ax):
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def learning_curves(runs):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey="row")
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12, hspace=.31, wspace=.17)
    fig.suptitle(f"{maze_label()} / Reward và khám phá, mean ± SD của 10 seed", fontsize=17, weight="bold", x=.035, ha="left", y=.97)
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
    fig.suptitle(f"{maze_label()} / Heatmap {start_step//1000}k–{stop_step//1000}k, đủ 10 seed mỗi nhóm", x=.035, y=.97, ha="left", fontsize=15, weight="bold")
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


def policy_learning_curves(runs):
    out=OUT/"policy"
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})

    def series(model,mode,seeds,field):
        records=[[r for r in runs[model,mode,seed]["logs"] if field in r] for seed in seeds]
        steps=np.array([r["step"] for r in records[0]])
        assert all(np.array_equal(steps,[r["step"] for r in rows]) for rows in records)
        return steps/1000,np.array([[r[field] for r in rows] for rows in records])

    def band(ax,x,values,color,label):
        mean=values.mean(0);sd=values.std(0,ddof=1)
        ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.2)
        ax.plot(x,mean,color=color,lw=2,label=label)

    def save(fig,name):
        fig.savefig(out/name,dpi=180,facecolor="white")
        plt.close(fig)
        print("SAVED",out/name,flush=True)

    for field,title,color,filename in (
        ("policy_entropy","Policy entropy DAC","#d66b26","dac_policy_entropy_mean_std.png"),
        ("mixture_entropy","Mixture entropy DAC trong code","#7548a2","dac_mixture_entropy_mean_std.png"),
    ):
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharex=True,sharey=True)
        fig.subplots_adjust(top=.79,bottom=.21,wspace=.15)
        fig.suptitle(maze_label()+" / "+title,fontsize=16,weight="bold",y=.97)
        for ax,mode in zip(axes,MODES):
            x,v=series("dac",mode,SEEDS,field)
            band(ax,x,v,color,"Mean ± 1 SD / 10 seed")
            ax.set_title(mode);ax.set_xlabel("Bước môi trường (nghìn)")
            ax.set_xlim(0,150);style(ax);ax.legend(frameon=False,fontsize=9)
        axes[0].set_ylabel(title)
        axes[0].set_ylim(-.5,2.6)
        fig.text(.06,.09,"Trục tuyến tính. Mean và sample SD tính trên đủ 10 seed, không cắt biên vùng mờ. Beta DAC cố định bằng 1.",fontsize=9)
        fig.text(.06,.04,"Entropy được ước lượng trên minibatch trạng thái từ replay buffer; không đo riêng tại vị trí agent đang đứng.",fontsize=9)
        save(fig,filename)

    fig,axes=plt.subplots(3,2,figsize=(13,11),sharex=True,sharey="row")
    fig.subplots_adjust(top=.87,bottom=.14,hspace=.36,wspace=.18)
    fig.suptitle(f"{maze_label()} / SAC: tách các run nổ entropy",fontsize=16,weight="bold",y=.98)
    colors=plt.get_cmap("tab10")
    for col,mode in enumerate(MODES):
        exploding=48 if mode=="steady" else 49
        regular=[seed for seed in SEEDS if seed!=exploding]
        x,v=series("sac",mode,regular,"policy_entropy")
        band(axes[0,col],x,v,"#277da8",f"Mean ± 1 SD / 9 seed; tách seed {exploding}")
        axes[0,col].set_title(mode)
        axes[0,col].legend(frameon=False,fontsize=9,loc="lower left")
        x,v=series("sac",mode,[exploding],"policy_entropy")
        axes[1,col].plot(x,v[0],color=colors(exploding-SEEDS[0]),lw=1.5,label=f"Chỉ seed {exploding}")
        axes[1,col].ticklabel_format(axis="y",style="sci",scilimits=(0,0))
        axes[1,col].legend(frameon=False,fontsize=9)
        for i,seed in enumerate(SEEDS):
            x,v=series("sac",mode,[seed],"temperature")
            axes[2,col].plot(x,v[0],color=colors(i),lw=1.25,label=f"Seed {seed}")
        axes[2,col].set_yscale("log")
        axes[2,col].set_xlabel("Bước môi trường (nghìn)")
        for ax in axes[:,col]:
            style(ax);ax.set_xlim(0,150)
    axes[0,0].set_ylabel("Policy entropy / 9 seed\nTrục tuyến tính")
    axes[1,0].set_ylabel("Policy entropy / seed nổ số\nTrục tuyến tính")
    axes[2,0].set_ylabel("Temperature từng seed\nTrục log; không có vùng SD")
    fig.legend(*axes[2,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.945),ncol=10,frameon=False,fontsize=8)
    fig.text(.065,.065,"Hàng 1: mean ± sample SD của 9 seed còn lại, không cắt biên. Hàng 2: seed được tách ra, vẫn giữ toàn bộ dữ liệu.",fontsize=9)
    fig.text(.065,.03,"Hàng 3: đủ 10 seed temperature, mỗi đường một seed; dùng trục log để đọc được nhiều bậc độ lớn, không gộp mean/SD.",fontsize=9)
    save(fig,"sac_entropy_temperature_per_seed.png")
    obsolete=out/"entropy_temperature_mean_std.png"
    if obsolete.exists():
        obsolete.unlink()
        print("REMOVED",obsolete,flush=True)


def policy_plots(runs):
    sys.path.insert(0, str(ROOT))
    import torch
    from dac_aes.action_processing import RefinedDACActor
    from dac_aes.environments import MazeCustomV5
    from matplotlib.patches import Patch

    out = OUT / "policy"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    def finish(fig, name):
        fig.savefig(out/name,dpi=180,facecolor="white")
        plt.close(fig)
        print("SAVED",out/name,flush=True)

    policy_learning_curves(runs)

    run=runs["sac","steady",44]
    cells=run["cells"]
    spots=[(71,53),(68,53),(53,61)]
    spot_colors=["#e8a21b","#9654c8","#14917b"]
    bouts=[]
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    fig.subplots_adjust(top=.8,bottom=.15,hspace=.23)
    fig.suptitle("SAC steady seed 44 / Ba ô trắng ở step 23k–25k",fontsize=16,weight="bold")
    steps=np.arange(23000,25101)
    axes[0].step(steps,cells[steps-1]%100,where="post",label="Chỉ số cell x",lw=1.5)
    axes[0].step(steps,cells[steps-1]//100,where="post",label="Chỉ số cell y",lw=1.5)
    handles=[]
    for (x,y),color in zip(spots,spot_colors):
        inside=cells==y*100+x
        edges=np.flatnonzero(np.diff(np.r_[False,inside,False]))
        spans=[(int(a+1),int(b),int(b-a)) for a,b in zip(edges[::2],edges[1::2])]
        bouts.append(spans)
        assert len(spans)==1
        lo,hi,n=spans[0]
        for ax in axes:ax.axvspan(lo,hi+1,color=color,alpha=.16)
        handles.append(Patch(facecolor=color,alpha=.4,label=f"({x},{y}): {n:,} bước liên tục"))
    logs=[r for r in run["logs"] if 22000<=r["step"]<=26000]
    axes[1].plot([r["step"] for r in logs],[r["policy_entropy"] for r in logs],"o-",c=COLORS["sac"],label="Policy entropy trong log")
    for ax in axes:
        ax.axvline(25000,c="#555555",ls="--",lw=1);style(ax);ax.set_xlim(23000,25100);ax.legend(frameon=False,fontsize=9)
    axes[0].set_ylabel("Chỉ số cell, không phải tọa độ chính xác")
    axes[1].set_ylabel("Entropy minibatch")
    axes[1].set_xlabel("Step môi trường; đường đứt tại 25k là timeout/reset")
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.91),ncol=3,frameon=False,fontsize=9)
    fig.text(.055,.055,"Chuỗi cell thực tế: ở một ô liên tục rồi chuyển sang ô khác; không qua lại giữa ba ô. Entropy bên dưới không đo riêng tại ba ô.",fontsize=9)
    finish(fig,"seed44_white_cells_timeline.png")

    torch.set_num_threads(1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator=torch.Generator(device=device).manual_seed(44150000)
    folder=CACHE/"artifacts"/run["metric"]["wandb_id"]
    actor_path=folder/"actor.pt"
    if not actor_path.exists():
        source=json.loads((folder/"artifact_source.json").read_text(encoding="utf-8"))
        artifact=get_api().artifact(source["artifact_name"],type="maze-results")
        artifact.get_entry("actor.pt").download(root=str(folder))
    cfg=dict(run["meta"]["config"]["env"]);cfg.pop("_target_")
    env=MazeCustomV5(**cfg);env.reset(seed=44)
    actor=RefinedDACActor(run["meta"]["config"]["training"]["hidden_dim"],2,2).to(device)
    actor.configure(env.make_action_processor().to(device))
    actor.load_state_dict(torch.load(actor_path,map_location=device,weights_only=True));actor.eval()
    exported={"checkpoint_step":np.array(150000),"spots":np.array(spots)}
    centers=np.array([[x+.5,y+.5] for x,y in spots])
    near=np.array([[71.5,53.001],[68.5,53.001],[53.001,61.5]])
    points=np.vstack((centers,near))
    with torch.no_grad():
        state=torch.tensor(points,dtype=torch.float64,device=device)
        distribution=actor.distribution(state)
        proposals=distribution.loc[:,None,:]+distribution.scale[:,None,:]*torch.randn((6,4096,2),dtype=torch.float64,device=device,generator=generator)
        actions=actor.process(state.repeat_interleave(4096,0),proposals.reshape(-1,2)).reshape(6,4096,2).cpu().numpy()
        means=distribution.loc.cpu().numpy();stds=distribution.scale.cpu().numpy()
    assert np.isfinite(actions).all() and np.abs(actions).max()<=1+1e-12
    exported.update(probe_positions=points,gaussian_mean=means,gaussian_std=stds,proposals=proposals.cpu().numpy(),processed_actions=actions)
    fig,axes=plt.subplots(2,3,figsize=(14,9),sharex=True,sharey=True)
    fig.subplots_adjust(top=.82,bottom=.13,hspace=.42,wspace=.18)
    fig.suptitle("SAC seed 44 / Action của actor CUỐI RUN, checkpoint 150k",fontsize=16,weight="bold")
    for row in range(2):
        for col in range(3):
            i=row*3+col;ax=axes[row,col];a=actions[i]
            same=np.all(np.floor(points[i]+a)==np.floor(points[i]),axis=1)
            avg=a.mean(0);mean_norm=np.linalg.norm(a,axis=1).mean()
            ax.scatter(a[:,0],a[:,1],s=2,alpha=.12,c=COLORS["sac"],rasterized=True)
            ax.quiver(0,0,avg[0],avg[1],angles="xy",scale_units="xy",scale=1,color="#dd6c28",width=.012,zorder=4)
            ax.axhline(0,c="#aaaaaa",lw=.6);ax.axvline(0,c="#aaaaaa",lw=.6)
            ax.set_title(f"s=({points[i,0]:.3f}, {points[i,1]:.3f})\nμ=({means[i,0]:.2f}, {means[i,1]:.2f}), σ=({stds[i,0]:.2g}, {stds[i,1]:.2g})",fontsize=9)
            ax.text(.04,.04,f"Cùng cell: {100*same.mean():.1f}%\nE[độ dài bước]: {mean_norm:.3g}",transform=ax.transAxes,fontsize=9,bbox=dict(fc="white",ec="none",alpha=.85))
            ax.set_xlim(-1.05,1.05);ax.set_ylim(-1.05,1.05);ax.set_aspect("equal");style(ax)
            if row==1:ax.set_xlabel("dx sau SAlpha")
            if col==0:ax.set_ylabel(("Tâm cell" if row==0 else "Cách tường 0,001")+"\ndy sau SAlpha")
            print("POLICY_PROBE",points[i].tolist(),"mean",means[i].tolist(),"std",stds[i].tolist(),"same_cell",round(float(same.mean()),4),"mean_step",round(float(mean_norm),6),flush=True)
    fig.text(.045,.075,"Mỗi ô 4.096 mẫu; mũi tên cam là action trung bình. μ và σ thuộc Gaussian trước SAlpha; các điểm là action thực thi sau SAlpha.",fontsize=9)
    fig.text(.045,.035,"Các vị trí probe được chọn trong cell, không phải tọa độ lịch sử đã lưu. Actor 150k không tái dựng actor ở các bước 23k–25k.",fontsize=9)
    finish(fig,"seed44_final_action_distributions.png")

    fig,axes=plt.subplots(1,3,figsize=(14,5.8))
    fig.subplots_adjust(top=.77,bottom=.23,right=.9,wspace=.25)
    fig.suptitle("SAC seed 44 / Hướng action trung bình quanh ba ô, actor 150k",fontsize=16,weight="bold")
    regions=[(68.1,74.9,53.001,57.9),(65.1,71.9,53.001,57.9),(53.001,57.9,58.1,64.9)]
    for i,((x0,x1,y0,y1),spot,ax) in enumerate(zip(regions,spots,axes)):
        xx,yy=np.meshgrid(np.arange(x0,x1+.01,.5),np.arange(y0,y1+.01,.5))
        grid=np.column_stack((xx.ravel(),yy.ravel()));averages=[];lengths=[]
        with torch.no_grad():
            for lo in range(0,len(grid),16):
                s=torch.tensor(grid[lo:lo+16],dtype=torch.float64,device=device);d=actor.distribution(s)
                raw=d.loc[:,None,:]+d.scale[:,None,:]*torch.randn((len(s),256,2),dtype=torch.float64,device=device,generator=generator)
                a=actor.process(s.repeat_interleave(256,0),raw.reshape(-1,2)).reshape(len(s),256,2).cpu().numpy()
                averages.append(a.mean(1));lengths.append(np.linalg.norm(a,axis=2).mean(1))
        avg=np.concatenate(averages);speed=np.linalg.norm(avg,axis=1)
        unit=np.divide(avg,speed[:,None],out=np.zeros_like(avg),where=speed[:,None]>0)*.32
        image=ax.quiver(grid[:,0],grid[:,1],unit[:,0],unit[:,1],speed,angles="xy",scale_units="xy",scale=1,cmap="viridis",clim=(0,2**.5),width=.006)
        ax.scatter([spot[0]+.5],[spot[1]+.5],s=55,marker="x",c="#dc6332",lw=2)
        ax.set_xlim(x0-.2,x1+.2);ax.set_ylim(y0-.2,y1+.2);ax.set_aspect("equal");ax.set_title(f"Quanh cell {spot}");ax.set_xlabel("x");ax.set_ylabel("y")
        exported[f"field_{i}_positions"]=grid;exported[f"field_{i}_mean_actions"]=avg;exported[f"field_{i}_mean_step_length"]=np.concatenate(lengths)
    fig.colorbar(image,cax=fig.add_axes([.93,.28,.015,.4]),label="Độ lớn vector action trung bình")
    fig.text(.045,.12,"Mỗi điểm lấy 256 mẫu. Mũi tên được đưa về cùng độ dài để thấy hướng; màu biểu diễn độ lớn vector trung bình.",fontsize=9)
    fig.text(.045,.075,"Dấu × là tâm cell. Vector trung bình nhỏ có thể do các hướng triệt tiêu nhau, không đồng nghĩa mọi action đều nhỏ.",fontsize=9)
    fig.text(.045,.03,"Chỉ là actor cuối run tại các vị trí probe; không suy ra đây là hướng policy khi mắc ở ba ô lúc 23k–25k.",fontsize=9)
    finish(fig,"seed44_final_action_fields.png")
    np.savez_compressed(out/"seed44_policy_probes.npz",**exported)
    env.close()


def attraction_fields(runs):
    sys.path.insert(0,str(ROOT))
    import torch
    from dac_aes.action_processing import RefinedDACActor
    from dac_aes.environments import MazeCustomV5

    torch.set_num_threads(1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out=OUT/"attraction_fields";out.mkdir(parents=True,exist_ok=True)
    fields={};exported={};scores={}
    samples=1024
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})

    def load_actor(run):
        spec=run["metric"]
        cfg=dict(run["meta"]["config"]["env"]);cfg.pop("_target_")
        env=MazeCustomV5(**cfg);env.reset(seed=spec["seed"])
        phase=int(run["logs"][-1]["phase"])
        actor=RefinedDACActor(run["meta"]["config"]["training"]["hidden_dim"])
        actor.configure(env.make_action_processor())
        path=CACHE/"artifacts"/spec["wandb_id"]/"actor.pt"
        if not path.exists():raise FileNotFoundError(f"Missing actor checkpoint: {path}")
        actor.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        actor=actor.to(device).eval();actor.processor.set_phase(phase)
        return env,actor,phase

    def probe(actor,points,noise):
        result={key:[] for key in ("raw_mean","std","executed_mean","neutral_mean","excess_mean","executed_se","collision_fraction")}
        with torch.no_grad():
            for start in range(0,len(points),12):
                s=torch.tensor(points[start:start+12],dtype=torch.float64,device=device)
                distribution=actor.distribution(s)
                raw=distribution.loc[:,None,:]+distribution.scale[:,None,:]*noise[None,:,:]
                neutral=distribution.scale[:,None,:]*noise[None,:,:]
                repeated=s[:,None,:].expand(-1,samples,-1).reshape(-1,2)
                actual=actor.process(repeated,raw.reshape(-1,2)).reshape(-1,samples,2)
                base=actor.process(repeated,neutral.reshape(-1,2)).reshape(-1,samples,2)
                pairs=(actual[:,:samples//2]+actual[:,samples//2:])*.5
                values={"raw_mean":distribution.loc,"std":distribution.scale,
                        "executed_mean":actual.mean(1),"neutral_mean":base.mean(1),
                        "excess_mean":(actual-base).mean(1),
                        "executed_se":pairs.std(1,unbiased=True)/(samples//2)**.5,
                        "collision_fraction":(torch.linalg.vector_norm(actual-raw,dim=-1)>1e-9).double().mean(1)}
                for key,value in values.items():result[key].append(value.cpu().numpy())
        result={key:np.concatenate(value) for key,value in result.items()}
        assert all(np.isfinite(value).all() for value in result.values())
        return result

    for mode in MODES:
        for seed in SEEDS:
            loaded={model:load_actor(runs[model,mode,seed]) for model in MODELS}
            masks={model:env._masks[phase] for model,(env,actor,phase) in loaded.items()}
            grid=np.array([(x,y) for y in np.arange(2.5,100,5) for x in np.arange(2.5,100,5)])
            ix=grid[:,0].astype(int);iy=grid[:,1].astype(int)
            points=grid[~(masks["sac"][iy,ix]|masks["dac"][iy,ix])]
            generator=torch.Generator(device=device).manual_seed(731000+seed)
            half=torch.randn((samples//2,2),dtype=torch.float64,device=device,generator=generator)
            noise=torch.cat((half,-half),dim=0)
            for model,(env,actor,phase) in loaded.items():
                run=runs[model,mode,seed]
                counts=np.bincount(run["cells"][-5000:],minlength=10000).reshape(100,100)
                total=np.bincount(run["cells"],minlength=10000).reshape(100,100)
                coarse=counts.reshape(10,10,10,10).sum(axis=(1,3))
                by,bx=np.unravel_index(coarse.argmax(),coarse.shape)
                sy,sx=np.mgrid[by*10:(by+1)*10,bx*10:(bx+1)*10]
                weights=counts[by*10:(by+1)*10,bx*10:(bx+1)*10]
                center=np.array([((sx+.5)*weights).sum(),((sy+.5)*weights).sum()])/weights.sum()
                visited=np.argwhere(total>0)[:,::-1]+.5
                near_visited=((points[:,None,:]-visited[None,:,:])**2).sum(-1).min(1)<=25
                values=probe(actor,points,noise)
                values.update(points=points,counts=counts,total_counts=total,mask=masks[model],
                              phase=np.array(phase),center=center,hot_tile=np.array([bx*10,by*10]),
                              concentration=np.array(weights.sum()/5000),
                              near_visited=near_visited)
                fields[model,mode,seed]=values
                for key,value in values.items():exported[f"{model}__{mode}__{seed}__{key}"]=value
                env.close()
            for source in MODELS:
                origin=fields[source,mode,seed]["center"]
                direction=origin-points;radius=np.linalg.norm(direction,axis=1)
                direction=direction/np.maximum(radius[:,None],1e-12)
                supported=fields["sac",mode,seed]["near_visited"]&fields["dac",mode,seed]["near_visited"]
                take=(radius>=5)&(radius<=20)&supported
                row={"n":int(take.sum())}
                for model in MODELS:
                    f=fields[model,mode,seed]
                    for key in ("raw_mean","executed_mean","neutral_mean","excess_mean"):
                        vector=f[key]
                        if key=="raw_mean":vector=vector/np.maximum(np.linalg.norm(vector,axis=1)[:,None],1e-12)
                        radial=(vector*direction).sum(1)
                        row[model+"_"+key]=float(radial[take].mean()) if take.sum()>=6 else np.nan
                    sectors=np.floor((np.arctan2(direction[:,1],direction[:,0])+np.pi)/(np.pi/2)).astype(int)%4
                    row[model+"_inward_sectors"]=sum(np.mean((f["excess_mean"]*direction).sum(1)[take&(sectors==sector)])>0
                        for sector in range(4) if (take&(sectors==sector)).sum()>=2)
                scores[mode,seed,source]=row
                prefix=f"score__{mode}__{seed}__{source}__"
                for key,value in row.items():exported[prefix+key]=np.array(value)
            del loaded
            print("FIELD_READY",mode,seed,"common_points",len(points),"supported_ring_n",
                  {source:scores[mode,seed,source]["n"] for source in MODELS},flush=True)

    np.savez_compressed(out/"attraction_fields.npz",samples=np.array(samples),**exported)
    attraction_field_figures(fields,scores)


def attraction_field_figures(fields=None,scores=None):
    out=OUT/"attraction_fields"
    if fields is None:
        z=np.load(out/"attraction_fields.npz")
        fields={};scores={}
        for key in z.files:
            parts=key.split("__")
            if len(parts)==4 and parts[0] in MODELS:
                model,mode,seed,field=parts
                fields.setdefault((model,mode,int(seed)),{})[field]=z[key]
            elif len(parts)==5 and parts[0]=="score":
                _,mode,seed,source,field=parts
                scores.setdefault((mode,int(seed),source),{})[field]=float(z[key])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
    for mode in MODES:
        for key,label in (("raw_mean","Hướng mean Gaussian trước xử lý"),("executed_mean","Hướng dịch chuyển trung bình sau xử lý va chạm")):
            fig,axes=plt.subplots(5,4,figsize=(16,19),sharex=True,sharey=True)
            fig.subplots_adjust(left=.045,right=.91,top=.94,bottom=.075,hspace=.24,wspace=.10)
            fig.suptitle(f"{maze_label()} / {mode} / {label}",fontsize=17,weight="bold",y=.985)
            for i,seed in enumerate(SEEDS):
                for j,model in enumerate(MODELS):
                    ax=axes[i//2,(i%2)*2+j];f=fields[model,mode,seed]
                    cmap=plt.get_cmap("hot").copy();cmap.set_bad("#080b0e")
                    im=ax.imshow(np.ma.masked_where(f["counts"]==0,f["counts"]),origin="lower",extent=(0,100,0,100),
                                 cmap=cmap,norm=LogNorm(vmin=1,vmax=1000),interpolation="nearest")
                    ax.imshow(np.ma.masked_where(~f["mask"],np.ones((100,100))),origin="lower",extent=(0,100,0,100),
                              cmap=matplotlib.colors.ListedColormap(["#7a858b"]),interpolation="nearest")
                    p=f["points"];vector=f[key];length=np.linalg.norm(vector,axis=1)
                    show=((np.floor(p[:,0]/5).astype(int)%2)==0)&((np.floor(p[:,1]/5).astype(int)%2)==0)
                    show&=length>(.03 if key=="executed_mean" else 1e-8)
                    unit=vector[show]/length[show,None]*5.5
                    supported=fields["sac",mode,seed]["near_visited"]&fields["dac",mode,seed]["near_visited"]
                    colors=np.array(["#36cfee" if ok else "#69747b" for ok in supported[show]])
                    ax.quiver(p[show,0],p[show,1],unit[:,0],unit[:,1],color=colors,angles="xy",scale_units="xy",scale=1,
                              width=.006,headwidth=3.4,headlength=4,zorder=4)
                    ax.add_patch(Rectangle(f["hot_tile"],10,10,fill=False,ec="#24ff8a",lw=1.1,zorder=5))
                    ax.scatter(*f["center"],s=25,c="#24ff8a",marker="+",lw=1.3,zorder=6)
                    ax.set_title(f"{LABELS[model]} / seed {seed} / ô nóng: {100*float(f['concentration']):.0f}% bước",fontsize=9)
                    ax.set_xticks([0,50,100]);ax.set_yticks([0,50,100]);ax.set_xlim(0,100);ax.set_ylim(0,100)
            cax=fig.add_axes([.935,.28,.012,.43]);fig.colorbar(im,cax=cax,label="Lượt ghé trong 145k–150k (log; bão hòa màu ở 1.000)")
            fig.text(.045,.045,"Mũi tên cùng độ dài, chỉ thể hiện hướng. Xanh lam: gần ô cả hai từng ghé ≤ 5 ô; xám: ngoài vùng này, không đưa vào so sánh.",fontsize=9)
            fig.text(.045,.024,"Mean sau xử lý < 0,03 không vẽ. Khung xanh lá: vùng 10×10 ghé nhiều nhất. Nền: lịch sử 145k–150k; actor và layout tại 150k.",fontsize=9)
            fig.text(.045,.006,"Mỗi vị trí lấy 1.024 mẫu; không rollout hoặc cập nhật mạng. Hướng tại vị trí chưa từng ghé có thể là ngoại suy của mạng.",fontsize=9)
            fig.savefig(out/f"{mode}_{key}_all_10_seeds.png",dpi=160);plt.close(fig)

    fixed_start={}
    for mode in MODES:
        for seed in SEEDS:
            p=fields["dac",mode,seed]["points"]
            direction=np.array([.5,.5])-p;radius=np.linalg.norm(direction,axis=1)
            direction/=radius[:,None]
            supported=fields["sac",mode,seed]["near_visited"]&fields["dac",mode,seed]["near_visited"]
            take=(radius>=5)&(radius<=30)&supported
            assert take.sum()>=6
            for model in MODELS:
                f=fields[model,mode,seed]
                mu=f["raw_mean"];unit=mu/np.maximum(np.linalg.norm(mu,axis=1)[:,None],1e-12)
                fixed_start[model,mode,seed]={
                    "n":int(take.sum()),
                    "raw":float((unit[take]*direction[take]).sum(1).mean()),
                    "executed":float((f["executed_mean"][take]*direction[take]).sum(1).mean()),
                    "neutral":float((f["neutral_mean"][take]*direction[take]).sum(1).mean()),
                    "excess":float((f["excess_mean"][take]*direction[take]).sum(1).mean()),
                }
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True,sharey="row")
    fig.subplots_adjust(top=.90,bottom=.16,hspace=.28,wspace=.17)
    fig.suptitle(f"{maze_label()} / Mức tập trung và hướng quay về start ở 150k",fontsize=16,weight="bold",y=.98)
    for col,mode in enumerate(MODES):
        for model in MODELS:
            axes[0,col].plot(SEEDS,[100*float(fields[model,mode,s]["concentration"]) for s in SEEDS],"o-",c=COLORS[model],label=LABELS[model])
            for row,key in enumerate(("raw","excess"),1):
                axes[row,col].plot(SEEDS,[fixed_start[model,mode,s][key] for s in SEEDS],"o-",c=COLORS[model],label=LABELS[model])
        axes[0,col].set_title(mode);axes[0,col].legend(frameon=False)
        for row in (1,2):axes[row,col].axhline(0,color="#727b83",ls="--",lw=1)
        for ax in axes[:,col]:style(ax);ax.set_xticks(SEEDS)
        axes[2,col].set_xlabel("Seed")
    axes[0,0].set_ylabel("% bước trong vùng 10×10 nóng nhất\nTrong 5k bước cuối")
    axes[1,0].set_ylabel("Hướng mean thô về start\nCosine: dương = quay về");axes[1,0].set_ylim(-1.05,1.05)
    axes[2,0].set_ylabel("Dịch chuyển về start vượt đối chứng\nÔ / bước; dương = quay về")
    fig.text(.065,.10,"Hai hàng dưới: điểm start cố định (0,5; 0,5), dùng cùng vị trí cho hai actor, cách start 5–30 ô; gần ô cả hai từng ghé ≤ 5 ô.",fontsize=9)
    fig.text(.065,.065,"Đối chứng mean = 0, giữ std, cùng nhiễu và xử lý va chạm. Hàng cuối = dịch chuyển actor − đối chứng, không phải lực vật lý.",fontsize=9)
    fig.text(.065,.03,"Mỗi chấm là một seed. Checkpoint cuối run; chưa xác định lúc hình thành hoặc nguyên nhân Q/R. Giữ cả các seed SAC nổ số.",fontsize=9)
    fig.savefig(out/"inward_motion_paired_seeds.png",dpi=180);plt.close(fig)
    for mode in MODES:
        print("START_SUMMARY",mode,flush=True)
        for model in MODELS:
            print(model,"concentration",round(np.mean([fields[model,mode,s]["concentration"] for s in SEEDS]),4),
                  "raw_toward_start",round(np.mean([fixed_start[model,mode,s]["raw"] for s in SEEDS]),4),
                  "excess_toward_start",round(np.mean([fixed_start[model,mode,s]["excess"] for s in SEEDS]),4),flush=True)
        diff=np.array([fixed_start["dac",mode,s]["excess"]-fixed_start["sac",mode,s]["excess"] for s in SEEDS])
        ci=np.quantile(np.random.default_rng(731).choice(diff,size=(10000,len(diff)),replace=True).mean(1),[.025,.975])
        print("DAC_minus_SAC_start_pull",round(float(diff.mean()),4),"bootstrap95",np.round(ci,4).tolist(),"positive_pairs",int((diff>0).sum()),flush=True)
    for mode in MODES:
        for source in MODELS:
            group=[scores[mode,s,source] for s in SEEDS]
            valid=[r for r in group if r["n"]>=6]
            print("FIELD_SUMMARY",mode,"region",source,"paired_seeds",len(valid),flush=True)
            for key in ("raw_mean","executed_mean","excess_mean"):
                a=np.array([r["dac_"+key] for r in valid]);b=np.array([r["sac_"+key] for r in valid])
                print(key,"DAC",round(float(a.mean()),4),"SAC",round(float(b.mean()),4),
                      "DAC_more_inward",int((a>b).sum()),"of",len(a),flush=True)
    print("SAVED attraction field figures and NPZ",out,flush=True)


def attraction_severity(runs):
    out=OUT/"attraction_fields"
    z=np.load(out/"attraction_fields.npz")
    values=np.empty((2,2,10,4));windows=np.empty((2,2,10,30,2));flags=np.zeros((2,10),dtype=bool)
    for mi,mode in enumerate(MODES):
        for si,seed in enumerate(SEEDS):
            def field(model,name):return z[f"{model}__{mode}__{seed}__{name}"]
            points=field("dac","points")
            toward=np.array([.5,.5])-points;radius=np.linalg.norm(toward,axis=1)
            toward/=radius[:,None]
            take=(radius>=5)&(radius<=30)&field("dac","near_visited")&field("sac","near_visited")
            assert take.sum()>=6
            sac_logs=runs["sac",mode,seed]["logs"]
            flags[mi,si]=any(abs(r.get("policy_entropy",0))>1e6 or r.get("temperature",0)>1e6 for r in sac_logs)
            for ai,model in enumerate(MODELS):
                run=runs[model,mode,seed]
                pull=float((field(model,"excess_mean")[take]*toward[take]).sum(1).mean())
                own=float(z[f"score__{mode}__{seed}__{model}__{model}_excess_mean"])
                values[mi,ai,si]=[100*float(field(model,"concentration")),np.count_nonzero(field(model,"counts")),pull,own]
                for wi in range(30):
                    counts=np.bincount(run["cells"][wi*5000:(wi+1)*5000],minlength=10000).reshape(100,100)
                    windows[mi,ai,si,wi]=[100*counts.reshape(10,10,10,10).sum(axis=(1,3)).max()/5000,np.count_nonzero(counts)]
    differences=values[:,1]-values[:,0]
    differences[:,:,1]*=-1
    intervals=np.empty((2,4,2))
    rng=np.random.default_rng(61005)
    for mi in range(2):
        for ki in range(4):
            boot=rng.choice(differences[mi,:,ki],size=(20000,10),replace=True).mean(1)
            intervals[mi,ki]=np.quantile(boot,[.025,.975])
    np.savez_compressed(out/"severity_comparison.npz",values=values,window_values=windows,
                        dac_minus_sac= differences,bootstrap95=intervals,sac_extreme_log=flags,
                        seeds=np.array(SEEDS),modes=np.array(MODES),models=np.array(MODELS),
                        metrics=np.array(["hot_10x10_percent","unique_cells_5k","start_pull","own_region_pull"]))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
    fig,axes=plt.subplots(4,2,figsize=(13,13),sharex=True,sharey="row")
    fig.subplots_adjust(top=.91,bottom=.20,hspace=.30,wspace=.18)
    fig.suptitle(f"{maze_label()} / DAC nặng hơn SAC ở thước đo nào?",fontsize=16,weight="bold",y=.98)
    labels=["Tập trung trong vùng 10×10\nDAC − SAC, điểm phần trăm",
            "Ít ô unique hơn trong 5k cuối\nSAC − DAC, số ô",
            "Quay về start mạnh hơn\nDAC − SAC, ô / bước",
            "Quay vào vùng riêng mạnh hơn\nDAC − SAC, ô / bước"]
    for mi,mode in enumerate(MODES):
        axes[0,mi].set_title(mode)
        for ki in range(4):
            ax=axes[ki,mi];v=differences[mi,:,ki];mean=float(v.mean());lo,hi=intervals[mi,ki]
            ax.axhline(0,c="#606a73",ls="--",lw=1)
            ax.plot(SEEDS,v,c="#afb8bf",lw=1,zorder=1)
            ax.scatter(SEEDS,v,c=np.where(v>0,COLORS["dac"],COLORS["sac"]),s=35,zorder=3)
            ax.vlines(53,lo,hi,colors="#1b2228",lw=2)
            ax.scatter([53],[mean],c="#1b2228",marker="D",s=40,zorder=4)
            ax.axvline(51.8,c="#b7bdc2",lw=.7)
            ax.set_xticks([*SEEDS,53],[*[str(s) for s in SEEDS],"Mean\n95% CI"])
            style(ax)
            if mi==0:ax.set_ylabel(labels[ki])
            if ki==3:ax.set_xlabel("Seed; chênh lệch dương = DAC nặng hơn")
    fig.text(.065,.12,"Hai hàng trên: lịch sử 145k–150k. Hai hàng dưới: checkpoint 150k; đã trừ đối chứng mean = 0 với cùng std và va chạm.",fontsize=9)
    fig.text(.065,.075,"Hàng 3 so tại cùng vị trí quanh start cố định. Hàng 4 đo quanh vùng nóng riêng của mỗi mô hình, không phải cùng tập vị trí.",fontsize=9)
    fig.text(.065,.03,"Điểm màu: từng seed. Điểm đen: mean chênh lệch; vạch đen: bootstrap 95% CI theo 10 cặp seed. Giữ cả seed SAC nổ số.",fontsize=9)
    fig.savefig(out/"severity_dac_minus_sac.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey="row")
    fig.subplots_adjust(top=.86,bottom=.13,hspace=.28,wspace=.18)
    fig.suptitle(f"{maze_label()} / Quanh quẩn thay đổi thế nào trong quá trình train?",fontsize=16,weight="bold",y=.98)
    x=(np.arange(30)+.5)*5
    for mi,mode in enumerate(MODES):
        for ai,model in enumerate(MODELS):
            for ki in range(2):
                ax=axes[ki,mi];v=windows[mi,ai,:,:,ki]
                for one in v:ax.plot(x,one,c=COLORS[model],alpha=.16,lw=.7)
                ax.plot(x,v.mean(0),c=COLORS[model],lw=2.2,label=LABELS[model]+" / mean 10 seed")
        axes[0,mi].set_title(mode)
        for ax in axes[:,mi]:style(ax);ax.legend(frameon=False,fontsize=8);ax.set_xlim(0,150)
        axes[1,mi].set_xlabel("Bước môi trường (nghìn; cửa sổ 5k không chồng lấn)")
    axes[0,0].set_ylabel("% bước trong vùng 10×10 ghé nhiều nhất");axes[0,0].set_ylim(0,102)
    axes[1,0].set_ylabel("Số ô unique trong mỗi cửa sổ 5k");axes[1,0].set_ylim(bottom=0)
    fig.text(.065,.055,"Đường mảnh: từng seed; đường đậm: mean 10 seed. Không có vùng SD. Ô nóng được chọn lại trong từng cửa sổ, không cố định từ cuối run.",fontsize=9)
    fig.savefig(out/"confinement_over_training.png",dpi=180);plt.close(fig)
    for mi,mode in enumerate(MODES):
        print("SEVERITY",mode,"SAC_extreme_seeds",[SEEDS[j] for j in np.flatnonzero(flags[mi])],flush=True)
        for ki,label in enumerate(("hot_percent","unique_5k","start_pull","own_region_pull")):
            d=differences[mi,:,ki]
            print(label,"SAC_mean",round(float(values[mi,0,:,ki].mean()),4),"DAC_mean",round(float(values[mi,1,:,ki].mean()),4),
                  "DAC_heavier_pairs",int((d>0).sum()),"mean_heavier",round(float(d.mean()),4),"CI95",np.round(intervals[mi,ki],4).tolist(),
                  "without_extreme_mean",round(float(d[~flags[mi]].mean()),4),flush=True)
    print("SAVED severity figures and NPZ",out,flush=True)


def dac_density_audit(runs):
    sys.path.insert(0,str(ROOT))
    import torch
    from dac_aes.action_processing import RefinedDACActor
    from dac_aes.environments import MazeCustomV5
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(2026048)
    out=OUT/"dac_density_audit";out.mkdir(parents=True,exist_ok=True)
    rows=[];exported={}
    selected=[runs["dac",mode,s] for mode in MODES for s in SEEDS]+[runs["sac","steady",48],runs["sac","steady",44]]
    for run in selected:
        spec=run["metric"];name=spec["run_id"];folder=CACHE/"artifacts"/spec["wandb_id"]
        cfg=dict(run["meta"]["config"]["env"]);cfg.pop("_target_")
        env=MazeCustomV5(**cfg);env.reset(seed=spec["seed"])
        phase=int(run["logs"][-1]["phase"]);mask=env._masks[phase]
        actor=RefinedDACActor(run["meta"]["config"]["training"]["hidden_dim"])
        actor.configure(env.make_action_processor());actor.load_state_dict(torch.load(folder/"actor.pt",map_location="cpu",weights_only=True));actor.processor.set_phase(phase);actor.eval()
        counts=np.bincount(run["cells"][-5000:],minlength=10000)
        recent=[]
        for cell in np.argsort(counts)[::-1]:
            y,x=divmod(int(cell),100)
            if not counts[cell] or mask[y,x]:continue
            recent.append(int(cell))
            if len(recent)==5:break
        edges=np.r_[0,np.flatnonzero(np.diff(run["cells"])!=0)+1,len(run["cells"])]
        stuck=[]
        for j in np.argsort(np.diff(edges))[::-1]:
            cell=int(run["cells"][edges[j]]);y,x=divmod(cell,100)
            if mask[y,x] or cell in stuck:continue
            stuck.append(cell)
            if len(stuck)==5:break
        chosen=list(dict.fromkeys(recent+stuck))
        points=[];kinds=[]
        for cell in chosen:
            y,x=divmod(cell,100)
            center=np.array([x+.5,y+.5]);points.append(center);kinds.append(0)
            for axis,direction in ((0,-1),(0,1),(1,-1),(1,1)):
                nx,ny=x+(direction if axis==0 else 0),y+(direction if axis==1 else 0)
                if 0<=nx<100 and 0<=ny<100 and not mask[ny,nx]:continue
                boundary=float((x if axis==0 else y)+(direction>0))
                p=center.copy();p[axis]=boundary-direction*.001;points.append(p);kinds.append(1)
                p=center.copy();p[axis]=np.nextafter(boundary,center[axis]);points.append(p);kinds.append(2)
        points.append(np.array([np.nextafter(0.,1.),1.5]));kinds.append(3)
        points=np.array(points);kinds=np.array(kinds);samples=512
        with torch.no_grad():
            s=torch.tensor(points,dtype=torch.float64).repeat_interleave(samples,0)
            d=actor.distribution(s);raw=d.loc+d.scale*torch.randn(d.loc.shape,dtype=torch.float64,generator=generator)
            action=actor.process(s,raw)
            lp=actor._projected_log_prob(s,action,d,raw)
            radius,distance,axis,delta,spatial=actor.processor.geometry(s,raw)
            collision=(radius>distance)|(spatial&((s+raw).gather(-1,axis)==s.gather(-1,axis)+delta))
            ar,ad,aa,dt,sp=actor.processor.geometry(s,action);bd=actor.processor.backed_delta(dt,sp)
            recognized=(action.gather(-1,aa)==bd)&(ar>0)
            wrong=(collision&~recognized).reshape(len(points),samples).numpy()
            zero=(action==0).all(1).reshape(len(points),samples).numpy()
            tiny=(torch.hypot(action[:,0],action[:,1])<.001).reshape(len(points),samples).numpy()
            length=torch.hypot(action[:,0],action[:,1]).reshape(len(points),samples).numpy()
            sigma=d.scale.reshape(len(points),samples,2)[:,0].numpy()
            logp=lp.reshape(len(points),samples).numpy()
        logs=[r for r in run["logs"] if "policy_entropy" in r]
        row=dict(run_id=name,model=spec["model"],mode=spec["mode"],seed=spec["seed"],
                 Hmin=min(r["policy_entropy"] for r in logs),Hmax=max(r["policy_entropy"] for r in logs),
                 Qmax=max(r["critic_loss"] for r in logs),sigma_min=float(sigma.min()),sigma_max=float(sigma.max()))
        for kind,label in enumerate(("center","near","closest","extreme")):
            take=kinds==kind
            row[label+"_n"]=int(take.sum())
            row[label+"_wrong"]=float(wrong[take].mean()) if take.any() else np.nan
            row[label+"_tiny"]=float(tiny[take].mean()) if take.any() else np.nan
            row[label+"_worst_logp"]=float(logp[take].min()) if take.any() else np.nan
        rows.append(row)
        print("DENSITY_AUDIT",row,flush=True)
        for field,value in dict(positions=points,kinds=kinds,log_pi=logp,wrong_branch=wrong,zero=zero,tiny=tiny,length=length,gaussian_std=sigma).items():exported[name+"__"+field]=value
        env.close()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey="row")
    fig.subplots_adjust(top=.85,bottom=.14,hspace=.25,wspace=.2)
    fig.suptitle(f"{maze_label()} / DAC, log lịch sử của đủ 20 runs",fontsize=16,weight="bold")
    for col,mode in enumerate(MODES):
        for i,seed in enumerate(SEEDS):
            logs=[r for r in runs["dac",mode,seed]["logs"] if "policy_entropy" in r]
            x=[r["step"]/1000 for r in logs];c=plt.get_cmap("tab10")(i)
            axes[0,col].plot(x,[r["policy_entropy"] for r in logs],c=c,label=f"Seed {seed}")
            axes[1,col].plot(x,[r["critic_loss"] for r in logs],c=c)
        axes[0,col].set_title(mode);axes[1,col].set_xlabel("Step (nghìn)")
        for ax in axes[:,col]:style(ax);ax.set_xlim(0,150)
    axes[0,0].set_ylabel("Policy entropy trong log");axes[1,0].set_ylabel("Critic loss (log)");axes[1,0].set_yscale("log")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.94),ncol=10,frameon=False,fontsize=8)
    fig.text(.05,.05,"Dữ liệu training đã ghi, không phải kết quả probe actor cuối run. Không loại bỏ seed hoặc thay thế giá trị lớn.",fontsize=9)
    fig.savefig(out/"dac_entropy_critic_all_seeds.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    fig.subplots_adjust(top=.82,bottom=.17,hspace=.25,wspace=.2)
    fig.suptitle("Actor DAC 150k / Tách probe thông thường và sát giới hạn số thực",fontsize=15,weight="bold")
    for col,mode in enumerate(MODES):
        g=[next(r for r in rows if r["model"]=="dac" and r["mode"]==mode and r["seed"]==seed) for seed in SEEDS]
        for key,label,color in (("center","Tâm cell", "#277da8"),("near","Cách tường 0,001","#da7437"),("closest","Sát tường nhất biểu diễn được","#7c4caa")):
            for row,metric in enumerate(("tiny","wrong")):
                axes[row,col].plot(SEEDS,[100*r[key+"_"+metric] for r in g],"o-",c=color,label=label)
        axes[0,col].set_title(mode);axes[1,col].set_xlabel("Seed")
        for ax in axes[:,col]:style(ax);ax.set_xticks(SEEDS);ax.set_ylim(-2,102)
    axes[0,0].set_ylabel("% mẫu có độ dài action < 0,001")
    axes[1,0].set_ylabel("% mẫu bị cắt nhưng không vào nhánh SAlpha")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.93),ncol=3,frameon=False)
    fig.text(.05,.09,"Mỗi run: 5 cell ghé nhiều nhất trong 5k cuối + 5 cell từng ở liên tục lâu nhất, còn đi được ở layout cuối; 512 mẫu/vị trí.",fontsize=9)
    fig.text(.05,.045,"Probe sát tường là vị trí tự chọn trong cell, không phải tọa độ đã ghi. Không dùng tỷ lệ này làm tỷ lệ lỗi xảy ra trong lịch sử.",fontsize=9)
    fig.savefig(out/"dac_final_policy_probe_audit.png",dpi=180);plt.close(fig)
    np.savez_compressed(out/"density_audit_probes.npz",**exported)
    print("SAVED DAC audit figures and NPZ",out,flush=True)


def episode_room_ratios(runs):
    selected_rooms=np.array([0,1,2,3])
    seed_ratios=np.empty((len(MODES),len(MODELS),len(SEEDS),4))
    episode_counts=np.zeros((len(MODES),len(MODELS),len(SEEDS)),dtype=int)
    partial_counts=np.zeros_like(episode_counts)
    exported={}
    for mi,mode in enumerate(MODES):
        for ai,model in enumerate(MODELS):
            for si,seed in enumerate(SEEDS):
                run=runs[model,mode,seed]
                folder=CACHE/"artifacts"/run["metric"]["wandb_id"]
                episodes=read_jsonl(folder/"episodes.jsonl")
                ends=[e for e in episodes if e["event"]=="end"]
                boundaries=[0]+[int(e["step"]) for e in ends]
                reasons=[int(e["episode_return"]>0) for e in ends]
                if boundaries[-1]<len(run["cells"]):
                    boundaries.append(len(run["cells"]));reasons.append(-1)
                counts=[];passages=[]
                for lo,hi in zip(boundaries,boundaries[1:]):
                    part=run["rooms"][lo:hi]
                    counts.append(np.bincount(part[part>=0],minlength=4))
                    passages.append(np.count_nonzero(part<0))
                counts=np.asarray(counts);denominator=counts.sum(1)
                assert (denominator>0).all(),f"Episode entirely in passage: {run['metric']['run_id']}"
                assert np.array_equal(denominator+passages,np.diff(boundaries))
                ratios=counts[:,selected_rooms]/denominator[:,None]
                seed_ratios[mi,ai,si]=ratios.mean(0)
                episode_counts[mi,ai,si]=len(ratios)
                partial_counts[mi,ai,si]=sum(r<0 for r in reasons)
                prefix=f"{model}__{mode}__{seed}__"
                for key,value in dict(boundaries=np.asarray(boundaries),room_counts=counts,
                                      passage_steps=np.asarray(passages),ratios=ratios,
                                      reset_reason=np.asarray(reasons)).items():exported[prefix+key]=value
    assert np.allclose(seed_ratios.sum(-1),1)
    means=seed_ratios.mean(2);variances=seed_ratios.var(2,ddof=1)
    out=OUT/"episode_room_occupancy";out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"episode_room_ratios.npz",seed_ratios=seed_ratios,mean=means,variance=variances,
                        episode_counts=episode_counts,partial_counts=partial_counts,
                        modes=np.array(MODES),models=np.array(MODELS),seeds=np.array(SEEDS),
                        rooms=np.array(["BL","BR","TL","TR"]),**exported)
    rows=[]
    for mi,mode in enumerate(MODES):
        for ai,model in enumerate(MODELS):
            rows.append(["Fixed (steady)" if mode=="steady" else "Drift",LABELS[model],
                         *[text for ri in range(4) for text in
                           (f"{means[mi,ai,ri]*100:.3f}",f"{variances[mi,ai,ri]*10000:.3f}")]])
            print("EPISODE_ROOM",mode,model,"mean_percent",np.round(means[mi,ai]*100,6).tolist(),
                  "variance_percentage_points_squared",np.round(variances[mi,ai]*10000,6).tolist(),
                  "episodes_by_seed",episode_counts[mi,ai].tolist(),"partial_episodes",partial_counts[mi,ai].tolist(),flush=True)
    fig,ax=plt.subplots(figsize=(17,4.6));ax.axis("off")
    fig.subplots_adjust(left=.025,right=.975,top=.82,bottom=.29)
    fig.suptitle(f"{maze_label()} / Tỷ lệ bước trong phòng, trung bình theo phiên rồi theo seed",fontsize=15,weight="bold",y=.96)
    headers=["Mode","Model",*[label for room in ("BL","BR","TL","TR") for label in (room+" mean (%)",room+" var (điểm %²)")]]
    table=ax.table(cellText=rows,colLabels=headers,cellLoc="center",loc="center",colWidths=[.10,.07]+[.09,.1175]*4)
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.2)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("#d2d7dc")
        if col>=2:
            mean_column=col%2==0
            cell.set_facecolor(("#c5dff5" if mean_column else "#f6d7a7") if row==0 else ("#e8f2fb" if mean_column else "#fff2df"))
        elif row==0:cell.set_facecolor("#e6edf3")
        if row==0:cell.set_text_props(weight="bold")
    fig.text(.035,.19,"Mỗi phiên: bước trong phòng / tổng bước trong BL+BR+TL+TR; loại bước ở khe cửa. BL = phòng start, BR = dưới phải, TL = trên trái, TR = trên phải.",fontsize=10)
    fig.text(.035,.12,"Mỗi seed: mean không trọng số của các phiên, gồm phiên cuối chưa kết thúc. Sau đó mean và sample variance (ddof=1) trên 10 seed.",fontsize=10)
    fig.text(.035,.05,"Mean hiển thị bằng %. Variance hiển thị bằng (điểm phần trăm)², không phải standard deviation. Bước ăn target thuộc phiên trước reset.",fontsize=10)
    fig.savefig(out/"room_ratios_mean_variance.png",dpi=180,facecolor="white");plt.close(fig)
    print("SAVED episode room ratio table and NPZ",out,flush=True)


def main():
    global PROTOCOL, CACHE, OUT, EPISODE_LENGTH
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--protocol", choices=("maze_custom_v4", "maze_custom_v5", "maze_custom_v6"), default="maze_custom_v4")
    parser.add_argument("--basic", action="store_true")
    parser.add_argument("--episode-length",type=int,choices=(1000,5000,10000))
    parser.add_argument("--policy", action="store_true")
    parser.add_argument("--policy-curves", action="store_true")
    parser.add_argument("--dac-audit", action="store_true")
    parser.add_argument("--attraction-fields", action="store_true")
    parser.add_argument("--attraction-severity", action="store_true")
    parser.add_argument("--episode-room-ratios", action="store_true")
    args = parser.parse_args()
    PROTOCOL = args.protocol
    EPISODE_LENGTH=args.episode_length or ({"maze_custom_v5":5000,"maze_custom_v6":1000}.get(PROTOCOL))
    suffix=f"reset_{EPISODE_LENGTH}" if EPISODE_LENGTH else ""
    CACHE = ROOT / "results/wandb_cache" / PROTOCOL / suffix
    OUT = ROOT / "reports" / PROTOCOL / suffix
    manifest = json.loads((ROOT / f"experiments/{PROTOCOL}.json").read_text(encoding="utf-8"))
    if EPISODE_LENGTH:
        manifest={**manifest,"runs":[s for s in manifest["runs"] if s["episode_length"]==EPISODE_LENGTH]}
    records = fetch(manifest, args.refresh, args.offline)
    print(f"PASS 40 unique finished runs match the {PROTOCOL} manifest", flush=True)
    if args.fetch_only:
        return
    if args.basic or PROTOCOL in ("maze_custom_v5","maze_custom_v6"):
        runs = {(s["model"],s["mode"],s["seed"]): load_and_validate(s,records[s["run_id"]])
                for s in manifest["runs"]}
        print("PASS 40 complete histories: reward, episode resets, unique visits and drift geometry",flush=True)
        if not args.validate_only:
            OUT.mkdir(parents=True,exist_ok=True)
            plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
            if args.episode_room_ratios:
                episode_room_ratios(runs)
            elif args.attraction_severity:
                if PROTOCOL != "maze_custom_v5":raise ValueError("Attraction severity comparison requires Maze v5")
                attraction_severity(runs)
            elif args.attraction_fields:
                if PROTOCOL != "maze_custom_v5":raise ValueError("Attraction field inspection requires Maze v5")
                attraction_fields(runs)
            elif args.dac_audit:
                if PROTOCOL != "maze_custom_v5":raise ValueError("DAC density audit requires Maze v5")
                dac_density_audit(runs)
            elif args.policy_curves:
                policy_learning_curves(runs)
            elif args.policy:
                if PROTOCOL != "maze_custom_v5":
                    raise ValueError("This policy inspection is for Maze v5")
                policy_plots(runs)
            else:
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
