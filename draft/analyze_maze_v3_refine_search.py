import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/wandb_cache/maze_custom_v3_refine"
OUT = ROOT / "reports/maze_custom_v3_refine/search_diagnosis"
MODELS = ("sac", "dac")
MODES = ("steady", "drift_random", "drift_fixed")
COLORS = {"sac": "#2b7c9f", "dac": "#d46a37"}
NAMES = {"sac": "SAC", "dac": "DAC"}
SEEDS = tuple(range(42, 48))


def read_lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def load_runs():
    runs = {}
    for path in sorted(CACHE.glob("maze_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["model"] not in MODELS:
            continue
        folder = CACHE / "artifacts" / doc["wandb_id"]
        cells = np.load(folder / "visited_cells.npy", allow_pickle=False).astype(int)
        assert cells.shape == (150000,) and doc["state"] == "finished"
        x, y = cells % 100, cells // 100
        inside = ((x < 48) | (x >= 53)) & ((y < 48) | (y >= 53))
        rooms = np.full(len(cells), -1, dtype=int)
        rooms[inside] = (x[inside] >= 53).astype(int) + 2 * (y[inside] >= 53)
        events = read_lines(folder / "events.jsonl")
        episodes = read_lines(folder / "episodes.jsonl")
        hits = np.array([e["step"] for e in events if e["event"] == "target_hit"], dtype=int)
        end = int(hits[0]) if len(hits) else len(cells)
        active = np.flatnonzero(np.isin(rooms[:end], (1, 2)))
        first = int(active[0] + 1) if len(active) else None
        novelty = np.zeros(len(cells), dtype=int)
        novelty[np.unique(cells, return_index=True)[1]] = 1
        target_novelty = novelty * np.isin(rooms, (1, 2))
        coverage = np.cumsum(target_novelty)
        if len(hits):
            target_cells = np.asarray(episodes[0]["target_cells"])
            hit_cell = np.array([x[end - 1], y[end - 1]])
            assert np.any(np.all(target_cells == hit_cell, axis=1))
        logs = read_lines(folder / "coverage.jsonl")
        logged_first = [r["first_crossing_steps"] + (30000 * r["phase"] if doc["mode"] != "steady" else 0)
                        for r in logs if r.get("first_crossing_steps") is not None]
        assert first == (min(logged_first) if logged_first else None)
        valid = np.flatnonzero(rooms >= 0)
        changed = np.flatnonzero(rooms[valid[1:]] != rooms[valid[:-1]]) + 1
        crossings = []
        projections = {e["step"] for e in events if e["event"] == "door_change" and e.get("door_projection")}
        for k in changed:
            previous, current = int(valid[k - 1] + 1), int(valid[k] + 1)
            reset = np.searchsorted(hits, current) > np.searchsorted(hits, previous)
            if reset or current in projections:
                continue
            source, destination = int(rooms[previous - 1]), int(rooms[current - 1])
            assert source ^ destination in (1, 2)
            crossings.append((current, source, destination))
        key = (doc["model"], doc["mode"], doc["seed"])
        assert key not in runs
        runs[key] = dict(doc=doc, cells=cells, x=x, y=y, rooms=rooms, events=events,
                         episodes=episodes, hits=hits, end=end, active=active,
                         first=first, novelty=target_novelty, coverage=coverage,
                         crossings=crossings)
    assert len(runs) == 36
    for model in MODELS:
        for seed in SEEDS:
            a, b = [runs[model, mode, seed]["cells"] for mode in ("steady", "drift_fixed")]
            assert np.array_equal(a[:30000], b[:30000])
            assert runs[model, "steady", seed]["end"] > 5000
    return runs


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)
    print(OUT / name)


def dot_mean(ax, values, position, color, label_seeds):
    values = np.asarray(values, dtype=float)
    mean, sd = values.mean(), values.std(ddof=1)
    ax.bar(position, mean, color=color, alpha=.78, width=.5, zorder=2)
    ax.errorbar(position, mean, yerr=sd, color="#425466", capsize=5, fmt="none", zorder=3)
    offsets = np.linspace(-.17, .17, len(values))
    ax.scatter(position + offsets, values, s=35, color=color, edgecolors="white", zorder=4)
    for dx, value, seed in zip(offsets, values, label_seeds):
        ax.annotate(str(seed), (position + dx, value), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.text(position, max(values.max(), mean + sd) * 1.07 + 5, f"{mean:.0f}", ha="center", weight="bold")


def early_comparison(runs):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    fig.subplots_adjust(left=.06, right=.985, top=.75, bottom=.23, wspace=.32)
    fig.suptitle("Steady / So sánh khám phá ban đầu khi chưa có reward", x=.035, ha="left", y=.97, fontsize=18, weight="bold")
    fig.text(.035, .875, "Hai ô bên trái: cùng 5.000 bước đầu, cả 12 runs đều chưa có reward. Chấm và số nhỏ là từng seed.", fontsize=10)
    titles = ["Thời gian ở hai phòng có target\ntrong 5.000 bước đầu", "Ô unique trong hai phòng có target\ntrong 5.000 bước đầu", "Ô unique trong 500 bước đầu tiên\nthực sự ở hai phòng có target"]
    for col, ax in enumerate(axes):
        for i, model in enumerate(MODELS):
            values, seeds = [], []
            for seed in SEEDS:
                run = runs[model, "steady", seed]
                if col == 0:
                    value = np.isin(run["rooms"][:5000], (1, 2)).sum()
                elif col == 1:
                    value = run["coverage"][4999]
                else:
                    if len(run["active"]) < 500:
                        continue
                    value = len(np.unique(run["cells"][run["active"][:500]]))
                values.append(value)
                seeds.append(seed)
            dot_mean(ax, values, i, COLORS[model], seeds)
        ax.set_title(titles[col], fontsize=11, pad=16)
        ax.set_xticks([0, 1], ["SAC\n6/6 seed" if col < 2 else "SAC\n5/6 seed đủ 500 bước",
                                  "DAC\n6/6 seed" if col < 2 else "DAC\n5/6 seed đủ 500 bước"])
        ax.set_ylabel("Số bước" if col == 0 else "Số ô unique")
        ax.set_ylim(bottom=0)
        ax.margins(y=.2)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.text(.035, .09, "Cột màu: mean; vạch: sample SD. Hai ô đầu giữ cả seed chưa qua phòng. Ô cuối chỉ tính seed đạt 500 bước ở phòng có target trước reward đầu.", fontsize=9)
    save(fig, "steady_early_search.png")


def room_time(runs):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), sharex=True)
    fig.subplots_adjust(left=.13, right=.985, top=.79, bottom=.20, wspace=.39)
    fig.suptitle("Steady / Agent ở đâu trước reward đầu tiên?", x=.035, y=.97, ha="left", fontsize=18, weight="bold")
    fig.text(.035, .895, "Mỗi hàng dừng ở lần ăn target đầu; nếu không ăn thì tính đủ 150k bước. Đây là mô tả từng run, không so ở cùng thời lượng.", fontsize=10)
    cols = ["#c9d1db", "#56a891", "#9c89b8", "#e3bd76"]
    for ax, model in zip(axes, MODELS):
        for i, seed in enumerate(SEEDS):
            run = runs[model, "steady", seed]
            r = run["rooms"][:run["end"]]
            values = [np.mean(r == 0), np.mean(np.isin(r, (1, 2))), np.mean(r == 3), np.mean(r == -1)]
            assert np.isclose(sum(values), 1)
            left = 0
            for value, color in zip(values, cols):
                ax.barh(i, 100 * value, left=left, height=.58, color=color)
                if value >= .1:
                    ax.text(left + 50 * value, i, f"{100 * value:.1f}%", ha="center", va="center", fontsize=10)
                left += 100 * value
        names = []
        for seed in SEEDS:
            run = runs[model, "steady", seed]
            status = f"+1 ở {run['end'] / 1000:.1f}k" if len(run["hits"]) else "0 reward / 150k"
            names.append(f"Seed {seed}\n{status}")
        ax.set_yticks(range(6), names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Tỷ lệ bước trước reward đầu (%)")
        ax.set_title(NAMES[model], color=COLORS[model], fontsize=14, weight="bold", pad=15)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
    fig.legend([Patch(color=c) for c in cols], ["Phòng start", "Hai phòng có target", "Phòng chéo", "Khe cửa"], ncol=4, loc="lower center", bbox_to_anchor=(.5, .08), frameon=False)
    fig.text(.035, .035, "Thời gian gồm cả đoạn đi từ start ban đầu. Reward đầu được lấy từ event từng bước; vị trí lấy từ visited_cells.npy.", fontsize=9)
    save(fig, "steady_room_time_before_first_reward.png")


def search_progress(runs):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.985, top=.82, bottom=.13, hspace=.42, wspace=.12)
    fig.suptitle("Steady / Tìm được thêm bao nhiêu ô khi thực sự ở phòng có target?", x=.035, y=.975, ha="left", fontsize=17, weight="bold")
    fig.text(.035, .92, "Trục ngang chỉ đếm bước trong hai phòng có target, bỏ thời gian ở start, phòng chéo và khe cửa. Mỗi đường dừng ở reward đầu hoặc cuối run.", fontsize=10)
    handles = [Line2D([0], [0], color=COLORS[m], lw=2, label=NAMES[m]) for m in MODELS]
    handles += [Line2D([0], [0], marker="*", color="none", markerfacecolor="#243c4d", markersize=11, label="Ăn reward đầu"),
                Line2D([0], [0], marker="o", color="none", markeredgecolor="#243c4d", markersize=6, label="Hết 150k, chưa ăn reward")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .895), ncol=4, frameon=False)
    for ax, seed in zip(axes.flat, SEEDS):
        messages = []
        for model in MODELS:
            run = runs[model, "steady", seed]
            active = run["active"]
            if not len(active):
                messages.append((model, f"{NAMES[model]}: chưa vào phòng có target"))
                continue
            values = np.cumsum(run["novelty"][:run["end"]])[active]
            n = len(values)
            ix = np.unique(np.r_[np.arange(0, n, max(1, n // 2000)), n - 1])
            ax.plot((ix + 1) / 1000, values[ix], color=COLORS[model], lw=1.8)
            hit = len(run["hits"]) > 0
            ax.scatter(n / 1000, values[-1], marker="*" if hit else "o", s=115 if hit else 40,
                       facecolor=COLORS[model] if hit else "white", edgecolor=COLORS[model], zorder=4)
            messages.append((model, f"{NAMES[model]}: {n / 1000:.2f}k bước / {values[-1]:,} ô"))
        for j, (model, message) in enumerate(messages):
            ax.text(.035, .94 - j * .08, message, transform=ax.transAxes, fontsize=9, color=COLORS[model], va="top")
        ax.axvline(.5, color="#adb8c4", ls=":", lw=.9)
        ax.set_xscale("log")
        ax.set_xlim(.025, 80)
        ax.set_ylim(0, 1900)
        ax.set_xticks([.1, .5, 1, 5, 10, 50], ["0,1", "0,5", "1", "5", "10", "50"])
        ax.set_title(f"Seed {seed}", fontsize=11)
        ax.grid(alpha=.17)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ô unique trong hai phòng có target")
    for ax in axes[-1]:
        ax.set_xlabel("Bước trong phòng có target (nghìn; thang log)")
    fig.text(.035, .035, "Đường ngang: tiếp tục ở phòng có target nhưng không thêm ô mới. So từng seed; không lấy mean của các đường bị dừng ở thời điểm khác nhau.", fontsize=10)
    save(fig, "steady_search_progress_before_first_reward.png")


def near_openings(run, openings, start, stop):
    x, y = run["x"][start:stop] + .5, run["y"][start:stop] + .5
    near = np.zeros(len(x), dtype=bool)
    for lo, hi in openings["vertical"]:
        near |= (x >= 43) & (x < 58) & (y >= lo) & (y < hi)
    for lo, hi in openings["horizontal"]:
        near |= (y >= 43) & (y < 58) & (x >= lo) & (x < hi)
    return near


def target_sensitivity(runs):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    fig.subplots_adjust(left=.045, right=.985, top=.79, bottom=.23, wspace=.28)
    fig.suptitle("Steady / Độ nhạy với vị trí target trong 5.000 bước đầu", x=.035, y=.97, ha="left", fontsize=18, weight="bold")
    fig.text(.035, .89, "Cùng đoạn chưa có reward của cả 12 runs. Bản đồ đếm số seed đã ghé ô, không đếm số lần lặp lại.", fontsize=10)
    wall = np.zeros((100, 100), dtype=bool)
    for i in range(5):
        for j in range(100):
            if not any(lo <= j < hi for lo, hi in ((15, 25), (75, 85))):
                wall[48 + i, j] = wall[j, 48 + i] = True
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#616e78")
    times = np.arange(100, 5001, 100)
    for ax, model in zip(axes[:2], MODELS):
        counts = np.zeros(10000, dtype=int)
        probabilities = []
        for seed in SEEDS:
            run = runs[model, "steady", seed]
            assert run["end"] > 5000
            counts[np.unique(run["cells"][:5000])] += 1
            p = []
            for step in times:
                cells = np.unique(run["cells"][:step])
                x, y = cells % 100, cells // 100
                right = np.count_nonzero((x >= 58) & (x <= 95) & (y >= 5) & (y <= 42))
                upper = np.count_nonzero((x >= 5) & (x <= 42) & (y >= 58) & (y <= 95))
                p.append(100 * (1 - (1 - right / 1444) * (1 - upper / 1444)))
            probabilities.append(p)
        im = ax.imshow(np.ma.array(counts.reshape(100, 100), mask=wall), origin="lower", extent=(0, 100, 0, 100), cmap=cmap, vmin=0, vmax=6, interpolation="nearest")
        for x, y in ((58, 5), (5, 58)):
            ax.add_patch(Rectangle((x, y), 38, 38, fill=False, ec="#808080", ls="--", lw=1))
        ax.scatter([75.5, 25.5], [25.5, 75.5], marker="x", s=70, c="#d03751", lw=2)
        ax.set_title(f"{NAMES[model]} / số seed đã ghé ô ở bước 5k", color=COLORS[model], fontsize=11)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        data = np.asarray(probabilities)
        mean, sd = data.mean(axis=0), data.std(axis=0, ddof=1)
        axes[2].plot(times / 1000, mean, color=COLORS[model], lw=2, label=f"{NAMES[model]}: {mean[-1]:.1f}% ở bước 5k")
        axes[2].fill_between(times / 1000, np.maximum(0, mean - sd), np.minimum(100, mean + sd), color=COLORS[model], alpha=.13)
        print("VIRTUAL_TARGET", model, "probability_percent_first5k", mean[-1])
    fig.colorbar(im, ax=axes[:2], orientation="horizontal", fraction=.045, pad=.11, ticks=range(7), label="Số seed đã ghé ô / 6")
    axes[2].set_title("Nếu chọn ngẫu nhiên một target mỗi phòng\ntrong hai vùng nét đứt", fontsize=11)
    axes[2].set_ylabel("Tỷ lệ cách đặt target đã được chạm ít nhất một ô (%)")
    axes[2].set_xlabel("Bước môi trường (nghìn)")
    axes[2].set_ylim(0, 55)
    axes[2].set_xlim(0, 5)
    axes[2].grid(alpha=.18)
    axes[2].legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(.035, .08, "Dấu × đỏ: hai target thật. Nét đứt: vùng lấy mẫu target của mode random, mỗi vùng 38 × 38 ô. Đường: mean ± sample SD của 6 seed.", fontsize=9)
    fig.text(.035, .035, "Tỷ lệ bên phải tính chính xác từ ô đã ghé, trên mọi cách chọn độc lập một target ở mỗi vùng. Đây là đối chiếu offline cho reward đầu, không train lại.", fontsize=9)
    save(fig, "steady_target_location_sensitivity_first5k.png")


def final_coverage_by_room(runs):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.8), sharey=True)
    fig.subplots_adjust(left=.065, right=.985, top=.78, bottom=.23, wspace=.2)
    fig.suptitle("150k bước / Chênh lệch SAC–DAC nằm ở những phòng nào?", x=.035, y=.97, ha="left", fontsize=18, weight="bold")
    fig.text(.035, .895, "Cột cộng số ô unique trung bình của 6 seed theo phòng. Chấm: tổng unique từng seed; vạch: sample SD của tổng.", fontsize=10)
    colors = ["#c9d1db", "#77b795", "#328c92", "#9c89b8", "#e3bd76"]
    for ax, mode in zip(axes, MODES):
        names = []
        for i, model in enumerate(MODELS):
            parts, totals, hits = [], [], 0
            for seed in SEEDS:
                run = runs[model, mode, seed]
                unique, first_indices = np.unique(run["cells"], return_index=True)
                rooms = run["rooms"][first_indices]
                values = [np.count_nonzero(rooms == room) for room in (0, 1, 2, 3, -1)]
                assert sum(values) == len(unique)
                parts.append(values)
                totals.append(len(unique))
                hits += bool(len(run["hits"]))
            mean_parts = np.mean(parts, axis=0)
            bottom = 0
            for value, color in zip(mean_parts, colors):
                ax.bar(i, value, bottom=bottom, width=.55, color=color)
                bottom += value
            mean, sd = np.mean(totals), np.std(totals, ddof=1)
            ax.errorbar(i, mean, yerr=sd, fmt="none", color="#435568", capsize=5, lw=1.2, zorder=4)
            offsets = np.linspace(-.16, .16, len(SEEDS))
            ax.scatter(i + offsets, totals, color="#243c4d", edgecolors="white", s=27, zorder=5)
            ax.text(i, max(max(totals), mean+sd)+130, f"{mean:,.0f}".replace(",", "."), ha="center", weight="bold")
            names.append(f"{NAMES[model]}\n{hits}/6 seed có reward")
            print("FINAL_COVERAGE", mode, model, "total_mean", mean, "SD", sd, "room_means", mean_parts.tolist())
        ax.set_xticks([0, 1], names, fontsize=10)
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(0, 5100)
        ax.set_title(mode, weight="bold", fontsize=12)
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Số ô unique tích lũy đến bước 150k")
    fig.legend([Patch(color=c) for c in colors], ["Start", "Phòng phải: có target", "Phòng trên: có target", "Phòng chéo", "Khe cửa"], ncol=5, loc="lower center", bbox_to_anchor=(.5,.095), frameon=False, fontsize=9)
    fig.text(.035, .045, "Tính đủ run, gồm cả thời gian sau reward và reset. Số trên cột là mean tổng unique; chênh lệch ở đây là mô tả 6 seed, không phải kết luận kiểm định.", fontsize=9)
    save(fig, "sac_dac_final_coverage_by_room.png")


def near_misses(runs):
    cases = [("dac", 43, 75, 25), ("dac", 44, 25, 75), ("dac", 46, 75, 25), ("sac", 44, 25, 75)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.5))
    fig.subplots_adjust(left=.05, right=.985, top=.72, bottom=.22, wspace=.31)
    fig.suptitle("Steady / Đã đi sát target nhưng vẫn kết thúc với 0 reward", x=.035, y=.97, ha="left", fontsize=18, weight="bold")
    fig.text(.035, .865, "Phóng to vùng 9 × 9 quanh target. Xanh: ô từng được ghé trong 150k bước; trắng: chưa ghé; viền đỏ: đúng ô target.", fontsize=10)
    for ax, (model, seed, tx, ty) in zip(axes, cases):
        run = runs[model, "steady", seed]
        assert not len(run["hits"])
        visited = np.zeros(10000, dtype=bool)
        visited[np.unique(run["cells"])] = True
        crop = visited.reshape(100, 100)[ty-4:ty+5, tx-4:tx+5]
        ax.imshow(crop, origin="lower", extent=(tx-4, tx+5, ty-4, ty+5), interpolation="nearest", cmap=ListedColormap(["#f4f6f8", "#50a18e"]), vmin=0, vmax=1)
        ax.add_patch(Rectangle((tx, ty), 1, 1, fill=False, ec="#d03751", lw=2.3))
        ax.scatter([tx+.5], [ty+.5], marker="x", color="#d03751", s=50)
        ax.set_xticks([tx-4, tx, tx+4])
        ax.set_yticks([ty-4, ty, ty+4])
        ax.set_xticks(np.arange(tx-4, tx+6), minor=True)
        ax.set_yticks(np.arange(ty-4, ty+6), minor=True)
        ax.grid(which="minor", color="white", lw=.65)
        c = np.unique(run["cells"])
        distance = np.max(np.abs(np.column_stack((c % 100, c // 100)) - [tx, ty]), axis=1).min()
        ax.set_title(f"{NAMES[model]} / seed {seed}\nTarget ({tx}, {ty}); cách gần nhất {distance} ô", color=COLORS[model], fontsize=10)
    fig.text(.035, .10, "Khoảng cách tính theo ô: max(|Δx|, |Δy|). Cách 1 ô nghĩa là từng vào một ô kề target, chưa vào chính ô target.", fontsize=10)
    fig.text(.035, .045, "Hiện tượng này có ở cả SAC lẫn DAC. Reward tại đúng một ô không đại diện đầy đủ cho mức phủ không gian.", fontsize=10)
    save(fig, "steady_zero_reward_target_near_misses.png")


def drift_interactions(runs):
    results = {}
    for mode in MODES[1:]:
        for model in MODELS:
            rows = []
            for seed in SEEDS:
                run = runs[model, mode, seed]
                old = run["episodes"][0]["door_openings"]
                cross_steps = np.array([c[0] for c in run["crossings"]])
                changes = [e for e in run["events"] if e["event"] == "door_change"]
                assert len(changes) == 4
                for event in changes:
                    step = event["step"]
                    start, stop = step - 1, step - 1 + 5000
                    x, y = run["x"][start:stop], run["y"][start:stop]
                    near_wall = (((x >= 43) & (x <= 57)) & ((y < 48) | (y >= 53))) | (((y >= 43) & (y <= 57)) & ((x < 48) | (x >= 53)))
                    new = event["door_openings"]
                    rows.append([
                        np.any((cross_steps >= step - 5000) & (cross_steps < step)),
                        near_wall.any(),
                        near_openings(run, old, start, stop).any(),
                        near_openings(run, new, start, stop).any(),
                        np.any((cross_steps >= step) & (cross_steps < step + 5000)),
                    ])
                    old = new
            results[model, mode] = np.asarray(rows, dtype=bool)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True)
    fig.subplots_adjust(left=.235, right=.98, top=.81, bottom=.13, wspace=.36, hspace=.42)
    fig.suptitle("Drift / Những lần đổi cửa có tác động gần đường agent đang đi không?", x=.035, y=.97, ha="left", fontsize=17, weight="bold")
    fig.text(.035, .91, "Mỗi ô tổng hợp 24 lần đổi cửa = 6 seed × 4 lần. Cửa đổi ở 30k, 60k, 90k, 120k; thống kê theo từng event.", fontsize=10)
    labels = ["Có qua phòng\ntrong 5k trước đổi", "Tới gần vách trong\ntrong 5k sau đổi", "Tới vị trí cửa cũ\ntrong 5k sau đổi", "Tới vị trí cửa mới\ntrong 5k sau đổi", "Có qua phòng\ntrong 5k sau đổi"]
    for row, mode in enumerate(MODES[1:]):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            data = results[model, mode]
            counts = data.sum(axis=0)
            percentages = counts / len(data) * 100
            ax.barh(range(5), percentages, color=COLORS[model], height=.6, alpha=.85)
            for i, (count, percent) in enumerate(zip(counts, percentages)):
                ax.text(percent + 1.5, i, f"{count}/24", va="center", fontsize=10)
            ax.set_yticks(range(5), labels, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, 118)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.grid(axis="x", alpha=.17)
            ax.set_axisbelow(True)
            ax.set_title(f"{NAMES[model]} / {mode}", color=COLORS[model], weight="bold", fontsize=12)
            if row == 1:
                ax.set_xlabel("Tỷ lệ lần đổi cửa (%)")
    fig.text(.035, .057, "Gần vách/cửa: dải cách mặt vách tối đa khoảng 5 ô, tính từ tọa độ ô. Các hàng có thể trùng nhau; tới gần cửa không đồng nghĩa đi qua.", fontsize=9)
    fig.text(.035, .027, "Qua phòng bỏ các lần teleport về start do reward và dịch vị trí do cửa đóng. Các lần đổi cùng seed có liên quan; biểu đồ này là mô tả, không phải kiểm định.", fontsize=9)
    save(fig, "drift_door_interactions.png")
    return results


def print_findings(runs, interactions):
    for model in MODELS:
        subset = [runs[model, "steady", seed] for seed in SEEDS]
        early_steps = [np.isin(r["rooms"][:5000], (1, 2)).sum() for r in subset]
        early_cells = [r["coverage"][4999] for r in subset]
        at_500 = [len(np.unique(r["cells"][r["active"][:500]])) for r in subset if len(r["active"]) >= 500]
        print(NAMES[model], "early_5k_mean_target_steps", np.mean(early_steps),
              "early_5k_mean_target_cells", np.mean(early_cells), "mean_cells_first500_target_steps", np.mean(at_500))
        for seed, r in zip(SEEDS, subset):
            active = r["active"]
            extra = {}
            if len(active) >= 10000:
                extra = {f"novel_{lo}_{lo+5000}": int(r["novelty"][active[lo:lo+5000]].sum())
                         for lo in range(0, len(active) - 4999, 5000)}
            print(NAMES[model], seed, "end", r["end"], "hit", bool(len(r["hits"])),
                  "target_steps", len(active), "target_unique", int(r["coverage"][r["end"] - 1]),
                  "start_pct", round(float(np.mean(r["rooms"][:r["end"]] == 0) * 100), 2), extra)
    for key, data in interactions.items():
        print("DRIFT", key, "counts/24", data.sum(axis=0).tolist())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#aab9c6", "text.color": "#243c4d",
                         "axes.labelcolor": "#243c4d", "axes.titlecolor": "#243c4d"})
    runs = load_runs()
    early_comparison(runs)
    room_time(runs)
    search_progress(runs)
    final_coverage_by_room(runs)
    target_sensitivity(runs)
    near_misses(runs)
    interactions = drift_interactions(runs)
    print_findings(runs, interactions)


if __name__ == "__main__":
    main()
