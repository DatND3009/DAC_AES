import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

import draft1 as curves

API_KEY = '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'

curves.API_KEY = API_KEY
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/maze_custom_v4/intensity"
MODELS = curves.MODELS
MODES = curves.MODES
SEEDS = curves.SEEDS
COLORS = curves.COLORS
LABELS = curves.LABELS
WINDOW = 1000


def square90(counts):
    prefix = np.pad(counts.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    for size in range(1, 101):
        mass = prefix[size:, size:] - prefix[:-size, size:] - prefix[size:, :-size] + prefix[:-size, :-size]
        if mass.max() >= .9 * counts.sum():
            y, x = np.unravel_index(mass.argmax(), mass.shape)
            return int(x), int(y), size, float(mass[y, x] / counts.sum() * 100)


def inspect_windows(run):
    cells = run["cells"]
    novelty = np.zeros(len(cells), dtype=bool)
    novelty[np.unique(cells, return_index=True)[1]] = True
    same = np.r_[False, cells[1:] == cells[:-1]]
    transitions = np.ones(len(cells), dtype=bool)
    transitions[0] = False
    for event in run["events"]:
        if event["event"] == "target_hit" and event["step"] < len(cells):
            transitions[event["step"]] = False
    metrics = {name: [] for name in ("unique", "new", "top10", "same", "overlap")}
    footprints = []
    previous = None
    for start in range(0, len(cells), WINDOW):
        part = cells[start:start+WINDOW]
        unique, counts = np.unique(part, return_counts=True)
        footprints.append(unique)
        metrics["unique"].append(len(unique))
        metrics["new"].append(novelty[start:start+WINDOW].sum())
        metrics["top10"].append(np.sort(counts)[-10:].sum() / len(part) * 100)
        good = transitions[start:start+WINDOW]
        metrics["same"].append(same[start:start+WINDOW][good].mean() * 100)
        metrics["overlap"].append(np.isin(part, previous).mean() * 100 if previous is not None else np.nan)
        previous = unique
    metrics = {k: np.asarray(v) for k, v in metrics.items()}
    assert metrics["new"].sum() == len(np.unique(cells))
    assert np.all(metrics["new"] <= metrics["unique"])
    assert all(np.all((v[np.isfinite(v)] >= 0) & (v[np.isfinite(v)] <= 100))
               for k, v in metrics.items() if k not in ("unique", "new"))
    run["intensity"] = metrics
    run["footprints"] = footprints
    late = cells[100000:]
    run["late_counts"] = np.bincount(late, minlength=10000).reshape(100, 100)
    run["square90"] = square90(run["late_counts"])


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)
    print("SAVED", OUT / name, flush=True)


def band(ax, x, values, model):
    mean, sd = values.mean(0), values.std(0, ddof=1)
    ax.plot(x, mean, color=COLORS[model], lw=1.7, label=LABELS[model])
    ax.fill_between(x, np.maximum(0, mean-sd), mean+sd, color=COLORS[model], alpha=.13)


def intensity_curves(runs):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey="col")
    fig.subplots_adjust(left=.06, right=.985, top=.81, bottom=.16, hspace=.34, wspace=.24)
    fig.suptitle("Maze v4 / Agent sử dụng không gian như thế nào trong từng 1.000 bước?", x=.035, y=.97, ha="left", fontsize=17, weight="bold")
    titles = [("unique", "Số ô khác nhau / 1k bước", "Số ô"),
              ("top10", "Thời gian ở 10 ô nhiều nhất", "% bước trong đoạn 1k"),
              ("same", "Hai bước liên tiếp ở cùng ô", "% cặp bước"),
              ("overlap", "Lặp ô của đoạn 1k trước", "% bước trong đoạn 1k")]
    for row, mode in enumerate(MODES):
        for col, (field, title, unit) in enumerate(titles):
            ax = axes[row, col]
            for model in MODELS:
                data = np.stack([runs[model, mode, s]["intensity"][field] for s in SEEDS])
                start = 1 if field == "overlap" else 0
                band(ax, np.arange(1, 151)[start:], data[:, start:], model)
            ax.set_title(f"{mode}\n{title}", fontsize=10)
            ax.set_ylabel(unit, fontsize=9)
            ax.set_xlim(0, 150)
            if field != "unique":
                ax.set_ylim(0, 100)
            curves.style(ax)
            if row == 1:
                ax.set_xlabel("Bước môi trường (nghìn)")
            if col == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.text(.035, .09, "Mean ± sample SD, đủ 10 seed mỗi nhóm. Ô là vùng 1×1. Số ô trong một đoạn gồm cả ô đã gặp từ trước.", fontsize=9)
    fig.text(.035, .045, "Cùng ô không đồng nghĩa đứng im vật lý. Cột cuối: phần bước ở các ô cũng đã được ghé trong 1.000 bước liền trước; bỏ cặp teleport khi tính cùng ô.", fontsize=9)
    save(fig, "intensity_curves_1k_mean_std.png")


def recurrence(runs):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.86, top=.86, bottom=.15, hspace=.25, wspace=.12)
    fig.suptitle("Tập ô được ghé có thay đổi theo thời gian không?", x=.035, y=.97, ha="left", fontsize=17, weight="bold")
    for row, seed in enumerate((48, 43)):
        for col, model in enumerate(MODELS):
            run = runs[model, "drift_fixed", seed]
            mask = np.zeros((150, 10000), dtype=np.uint16)
            for i, footprint in enumerate(run["footprints"]):
                mask[i, footprint] = 1
            both = mask @ mask.T
            sizes = mask.sum(1)
            similarity = 100 * both / (sizes[:, None] + sizes[None, :] - both)
            ax = axes[row, col]
            im = ax.imshow(similarity, origin="lower", extent=(0, 150, 0, 150), vmin=0, vmax=100, cmap="viridis", interpolation="nearest")
            ax.set_title(f"{LABELS[model]} / drift_fixed / seed {seed}", fontsize=10)
            ax.set_xticks([0, 50, 100, 150]); ax.set_yticks([0, 50, 100, 150])
            if col == 0:
                ax.set_ylabel("Thời điểm đoạn thứ hai (nghìn bước)")
            if row == 1:
                ax.set_xlabel("Thời điểm đoạn thứ nhất (nghìn bước)")
    cax = fig.add_axes([.89, .22, .02, .53])
    fig.colorbar(im, cax=cax, label="Ô chung / tổng ô của hai đoạn (%)")
    fig.text(.035, .06, "Mỗi ô màu so hai đoạn 1.000 bước. Vàng: dùng lại gần như cùng tập ô. Tím: hai tập ô ít trùng nhau.", fontsize=9)
    fig.text(.035, .025, "Các khối kéo dài ngoài đường chéo cho biết vùng hoạt động được dùng lặp qua nhiều đoạn thời gian. Cả bốn run đều không có reward.", fontsize=9)
    save(fig, "footprint_recurrence_seed48_seed43.png")


def seed48_curves(runs):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    fig.subplots_adjust(left=.07, right=.985, top=.83, bottom=.14, wspace=.25, hspace=.38)
    fig.suptitle("Drift seed 48 / Di chuyển cục bộ, vùng lặp và entropy", x=.035, y=.97, ha="left", fontsize=17, weight="bold")
    fig.text(.035, .91, "Cả SAC và DAC đều không có reward trong 150k bước, không có reset sau khởi tạo.", fontsize=10)
    for model in MODELS:
        r = runs[model, "drift_fixed", 48]
        x = np.arange(1, 151)
        axes[0, 0].plot(x, [e["visited_cells"] for e in r["logs"]], color=COLORS[model], label=LABELS[model])
        for ax, field in zip((axes[0,1], axes[0,2], axes[1,0], axes[1,1]), ("unique", "new", "same", "overlap")):
            ax.plot(x, r["intensity"][field], color=COLORS[model], lw=1.4)
        axes[1,2].plot(x, [e.get("policy_entropy", np.nan) for e in r["logs"]], color=COLORS[model], lw=1.5, label=f"{LABELS[model]}: policy entropy")
        if model == "dac":
            axes[1,2].plot(x, [e.get("mixture_entropy", np.nan) for e in r["logs"]], color=COLORS[model], ls="--", lw=1.5, label="DAC: mixture entropy")
    titles = ["Ô unique tích lũy", "Ô khác nhau trong từng đoạn 1k", "Ô mới toàn run trong từng đoạn 1k",
              "Hai bước liên tiếp ở cùng ô (%)", "Lặp ô của đoạn 1k trước (%)", "Entropy được log khi cập nhật"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, fontsize=10)
        curves.style(ax)
        ax.set_xlim(0, 150)
    axes[0,0].legend(frameon=False)
    axes[1,2].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Bước môi trường (nghìn)")
    fig.text(.035, .055, "Entropy trong log được ước lượng trên minibatch replay; không phải phép đo riêng tại state hiện agent đang đứng.", fontsize=9)
    fig.text(.035, .025, "Đoạn 100k–150k: SAC ghé 1.626 ô khác nhau; DAC ghé 108 ô. Đây là ô đã dùng trong đoạn, gồm cả ô cũ.", fontsize=9)
    save(fig, "seed48_motion_and_entropy.png")


def spatial_maps(runs):
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 9))
    fig.subplots_adjust(left=.065, right=.87, top=.85, bottom=.11, hspace=.26, wspace=.18)
    fig.suptitle("Drift seed 48 / Đi đâu lúc đầu, ở đâu lúc cuối?", x=.035, y=.97, ha="left", fontsize=17, weight="bold")
    cmap = plt.get_cmap("hot").copy(); cmap.set_bad("#050505")
    arrays = {}
    for row, model in enumerate(MODELS):
        r = runs[model, "drift_fixed", 48]
        for col, (lo, hi, label) in enumerate(((0, 5000, "0–5k"), (100000, 150000, "100k–150k"), (100000, 150000, "100k–150k, phóng to start"))):
            counts = np.bincount(r["cells"][lo:hi], minlength=10000).reshape(100,100)
            if col != 2:
                arrays[f"{model}__{lo}_{hi}"] = counts
            frequency = 100 * counts / (hi-lo)
            ax = axes[row,col]
            im = ax.imshow(np.ma.masked_where(counts==0,frequency), origin="lower", extent=(0,100,0,100), cmap=cmap,
                           norm=LogNorm(vmin=.01,vmax=10), interpolation="nearest")
            if col < 2:
                ax.add_patch(Rectangle((48,0),5,100,fill=False,ec="#7d8990",lw=.6,ls=":"))
                ax.add_patch(Rectangle((0,48),100,5,fill=False,ec="#7d8990",lw=.6,ls=":"))
                ax.set_xticks([0,50,100]);ax.set_yticks([0,50,100])
            else:
                ax.set_xlim(0,15);ax.set_ylim(0,15);ax.set_xticks([0,5,10,15]);ax.set_yticks([0,5,10,15])
            if col == 1:
                x,y,size,mass=r["square90"]
                ax.add_patch(Rectangle((x,y),size,size,fill=False,ec="#20d8e7",lw=1.2))
            unique=np.count_nonzero(counts)
            ax.set_title(f"{LABELS[model]} / {label}\n{unique:,} ô dùng trong đoạn" if col<2 else f"{LABELS[model]} / {label}",fontsize=9)
    cax=fig.add_axes([.9,.21,.02,.54]);fig.colorbar(im,cax=cax,label="Tỷ lệ bước tại ô (%) trong cả đoạn")
    fig.text(.035,.055,"Thang màu chung đã chuẩn hóa theo số bước. Viền xanh: hình vuông nhỏ nhất chứa ít nhất 90% bước của đoạn 100k–150k.",fontsize=9)
    fig.text(.035,.025,"Ô sáng là nơi ghé thường xuyên, không tự chứng minh đi xa hay khám phá tốt. Cột phải phóng to cùng vùng 15×15 ở góc start.",fontsize=9)
    np.savez_compressed(OUT/"seed48_intensity_heatmaps.npz",**arrays)
    save(fig,"seed48_spatial_intensity.png")


def actor_fields(runs):
    import torch
    from dac_aes.action_processing import RefinedDACActor
    from dac_aes.environments import MazeCustomV4
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1);torch.manual_seed(481)
    grid=np.arange(1.5,15,1.)
    xx,yy=np.meshgrid(grid,grid);points=np.column_stack((xx.ravel(),yy.ravel()))
    fig,axes=plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.98,top=.77,bottom=.18,wspace=.16)
    fig.suptitle("Actor cuối run / Action kỳ vọng trong góc phòng start",x=.035,y=.97,ha="left",fontsize=16,weight="bold")
    fig.text(.035,.885,"Seed 48, drift_fixed. Mỗi mũi tên là action sau SAlpha trung bình từ 1.024 mẫu tại đúng vị trí đó; không chạy rollout.",fontsize=9)
    fields={}
    for ax,model in zip(axes,MODELS):
        run=runs[model,"drift_fixed",48]
        cfg=dict(run["meta"]["config"]["env"]);cfg.pop("_target_")
        env=MazeCustomV4(**cfg);env.reset(seed=48)
        actor=RefinedDACActor(run["meta"]["config"]["training"]["hidden_dim"],2,2).to(device)
        actor.configure(env.make_action_processor().to(device))
        folder=curves.CACHE/"artifacts"/run["metric"]["wandb_id"]
        actor.load_state_dict(torch.load(folder/"actor.pt",map_location=device,weights_only=True))
        actor.processor.set_phase(run["metric"]["door_changes"])
        means=[]
        with torch.no_grad():
            for lo in range(0,len(points),28):
                s=torch.tensor(points[lo:lo+28],dtype=torch.float64,device=device)
                distribution=actor.distribution(s)
                proposal=distribution.loc[:,None,:]+distribution.scale[:,None,:]*torch.randn((len(s),1024,2),dtype=torch.float64,device=device)
                action=actor.process(s.repeat_interleave(1024,dim=0),proposal.reshape(-1,2)).reshape(len(s),1024,2)
                means.append(action.mean(1).cpu().numpy())
        mean=np.concatenate(means);fields[model]=mean
        assert np.isfinite(mean).all() and (np.abs(mean)<=1).all()
        ax.imshow(run["late_counts"],origin="lower",extent=(0,100,0,100),cmap="Greys",norm=LogNorm(vmin=1,vmax=max(2,int(run["late_counts"].max()))),interpolation="nearest",alpha=.7)
        ax.quiver(points[:,0],points[:,1],mean[:,0],mean[:,1],color=COLORS[model],angles="xy",scale_units="xy",scale=1,width=.004)
        ax.set_xlim(0,15);ax.set_ylim(0,15);ax.set_aspect("equal")
        ax.set_title(LABELS[model],color=COLORS[model],weight="bold")
        ax.set_xlabel("x");ax.set_ylabel("y")
        print("ACTOR_FIELD",model,"mean_speed_of_expected_action",float(np.linalg.norm(mean,axis=1).mean()),"device",str(device),flush=True)
    np.savez_compressed(OUT/"seed48_final_actor_fields.npz",points=points,**fields)
    fig.text(.035,.075,"Nền xám: các ô từng ghé trong 100k–150k. Các điểm hỏi đều cách tường đủ xa để bước nằm trong [-1,1] không chạm tường.",fontsize=9)
    fig.text(.035,.03,"Chỉ mô tả checkpoint ở 150k, không tái dựng policy của toàn bộ quỹ đạo trước đó. SAC cũng có thể tạo vùng hút cục bộ.",fontsize=9)
    save(fig,"seed48_final_actor_action_field.png")


def print_findings(runs):
    for mode in MODES:
        for model in MODELS:
            group=[runs[model,mode,s] for s in SEEDS]
            for lo,hi in ((1,5),(50,100),(100,150)):
                print("INTENSITY",model,mode,lo,hi,{k:round(float(np.mean([r["intensity"][k][lo:hi].mean() for r in group])),3) for k in ("unique","new","top10","same","overlap")},flush=True)
            print("LATE_SEEDS",model,mode,[(s,round(runs[model,mode,s]["intensity"]["unique"][100:].mean(),1),round(runs[model,mode,s]["intensity"]["same"][100:].mean(),1)) for s in SEEDS],flush=True)
    for seed in (48,43):
        for model in MODELS:
            r=runs[model,"drift_fixed",seed]
            late=r["cells"][100000:];counts=np.bincount(late,minlength=10000)
            print("CASE",model,seed,"late_unique",np.count_nonzero(counts),"square90",r["square90"],"metrics",{k:round(float(r["intensity"][k][100:].mean()),3) for k in r["intensity"]},flush=True)
            for lo,hi in ((1000,5000),(100000,150000)):
                logs=[h for h in r["logs"] if lo<h["step"]<=hi]
                print("ENTROPY",model,seed,lo,hi,{k:round(float(np.mean([h[k] for h in logs])),5) for k in ("policy_entropy","mixture_entropy","temperature","ratio_loss") if all(k in h for h in logs)},flush=True)


def entropy_inspection_data():
    import math
    import torch

    cache = ROOT / "results/wandb_cache/maze_v4_entropy_inspection"
    index = json.loads((cache / "runs.json").read_text(encoding="utf-8"))
    data, initial, source, signature = {}, None, None, None
    for branch in "ABCD":
        folder = cache / index[branch]["id"]
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        logs = curves.read_jsonl(folder / "coverage.jsonl")
        probes = curves.read_jsonl(folder / "action_inspection.jsonl")
        updates = curves.read_jsonl(folder / "update_inspection.jsonl")
        cells = np.load(folder / "visited_cells.npy")
        assert index[branch]["state"] == "finished" and summary["total_steps"] == 20000
        assert len(cells) == 20000 and np.unique(cells).size == summary["visited_cells"]
        assert [h["step"] for h in logs] == [1000, *range(1500, 20001, 500)]
        assert [h["step"] for h in probes] == [h["step"] for h in updates] == list(range(1500, 20001, 500))
        assert all(h["visited_cells"] == np.unique(cells[:h["step"]]).size for h in logs)
        assert summary["total_reward"] == summary["completed_episodes"] == 0
        assert meta["branch"] == branch
        if source is None:
            source, signature = meta["source_sha256"], meta["shared_warmup_sha256"]
        assert meta["source_sha256"] == source and meta["shared_warmup_sha256"] == signature
        checkpoint = torch.load(folder / "checkpoint_001000.pt", map_location="cpu", weights_only=False)
        if initial is None:
            initial = checkpoint
        for name in ("actor", "q1", "q2", "value", "value_target", "ratio"):
            assert all(torch.equal(value, initial["agent"][name][key]) for key, value in checkpoint["agent"][name].items())
        for array, other in zip(checkpoint["replay"], initial["replay"]):
            np.testing.assert_array_equal(array, other)
        assert torch.equal(checkpoint["rng"]["torch"], initial["rng"]["torch"])
        assert all(torch.equal(a, b) for a, b in zip(checkpoint["rng"]["cuda"], initial["rng"]["cuda"]))
        final = torch.load(folder / "checkpoint_020000.pt", map_location="cpu", weights_only=False)
        assert final["step"] == 20000 and len(final["replay"][0]) == 20000
        after = final["replay"][3]
        np.testing.assert_allclose(after-final["replay"][0], final["replay"][1], rtol=1e-8, atol=1e-12)
        from dac_aes.action_processing import RefinedDACActor
        actor = RefinedDACActor(meta["config"]["training"]["hidden_dim"], 2, 2)
        actor.configure(final["env"].make_action_processor())
        actor.load_state_dict(final["agent"]["actor"])
        with torch.no_grad():
            distribution = actor.distribution(torch.as_tensor(final["state"], dtype=torch.float64).reshape(1, 2))
        final_mean = distribution.loc[0].numpy()
        final_std = distribution.scale[0].numpy()
        encoded = np.floor(after[:, 1]).astype(int) * 100 + np.floor(after[:, 0]).astype(int)
        np.testing.assert_array_equal(cells, encoded)
        for row in logs:
            assert all(np.isfinite(v) for v in row.values() if isinstance(v, (int, float)))
        for row in updates:
            arrays = {name: np.asarray(value) for name, value in row.items() if name != "step"}
            assert all(np.isfinite(a).all() for a in arrays.values())
            policy = -arrays["policy_log_pi"]
            replay = arrays["replay_surprise_raw"]
            log_ratio32 = np.log(arrays["ratio_replay"].astype(np.float32)) - np.float32(math.log(.5))
            np.testing.assert_allclose(replay, log_ratio32.astype(np.float64) - arrays["replay_log_pi"],
                                       rtol=1e-6, atol=3e-6)
            mixed = .5 * arrays["policy_surprise"] + .5 * np.clip(replay, -2, 2)
            np.testing.assert_allclose(mixed, arrays["mixture_entropy"])
            selected = mixed if branch in "AC" else policy
            np.testing.assert_allclose(selected, arrays["selected_value_entropy"])
            np.testing.assert_allclose(arrays["value_target"], arrays["q_policy"] + selected)
            actor = (.5 * (arrays["policy_log_pi"] - np.log(arrays["ratio_policy"])) if branch in "AB" else arrays["policy_log_pi"]) - arrays["q_policy"]
            log = next(h for h in logs if h["step"] == row["step"])
            np.testing.assert_allclose(actor.mean(), log["actor_loss"], rtol=1e-6, atol=1e-7)
        novelty = np.zeros(len(cells), dtype=int)
        novelty[np.unique(cells, return_index=True)[1]] = 1
        window_unique = np.array([np.unique(cells[i:i+1000]).size for i in range(0, 20000, 1000)])
        x, y = cells % 100, cells // 100
        rooms = np.where((x < 48) & (y < 48), 0,
                         np.where((x >= 53) & (y < 48), 1,
                                  np.where((x < 48) & (y >= 53), 2,
                                           np.where((x >= 53) & (y >= 53), 3, 4))))
        anchor = []
        for row in probes:
            p = next(p for p in row["probes"] if p["state"] == [9.5, 7.5])
            q = p["q_min"][10] - p["q_min"][11]
            pi = p["actor_policy_bonus"][10] - p["actor_policy_bonus"][11]
            ratio = p["actor_ratio_bonus_raw"][10] - p["actor_ratio_bonus_raw"][11] if branch in "AB" else 0.
            probability = .5 * math.erfc(-p["mean"][1] / p["std"][1] / math.sqrt(2))
            anchor.append([row["step"], q, pi, ratio, q+pi+ratio, probability])
        data[branch] = {"meta": meta, "summary": summary, "logs": logs, "probes": probes,
                        "updates": updates, "cells": cells, "novelty": novelty.reshape(20, 1000).sum(1),
                        "window_unique": window_unique, "rooms": rooms, "anchor": np.array(anchor),
                        "positions": after, "action_length": np.linalg.norm(final["replay"][1], axis=1),
                        "final_mean": final_mean, "final_std": final_std,
                        "events": curves.read_jsonl(folder / "events.jsonl")}
        print("INSPECT", branch, "cells", summary["visited_cells"], "new_after_5k", int(novelty[5000:].sum()),
              "new_last_5k", int(novelty[15000:].sum()),
              "room_cells", [int(np.unique(cells[rooms == i]).size) for i in range(5)], flush=True)
        late = [h for h in logs if h["step"] > 10000]
        print("LATE_GRADIENT_COSINE", branch,
              {k: round(float(np.mean([h[k] for h in late])), 4) for k in
               ("gradient/actor_q_actor_pi_cosine", "gradient/actor_q_actor_ratio_cosine", "gradient/actor_pi_actor_ratio_cosine")})
    print("PASS 4 complete runs: identical source, warm-up weights/replay/RNG; actual losses and value targets verified")
    return data


def entropy_inspection():
    import math
    import torch
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    torch.set_num_threads(1)
    data = entropy_inspection_data()
    out = ROOT / "reports/maze_v4_entropy_inspection"
    out.mkdir(parents=True, exist_ok=True)
    colors = dict(zip("ABCD", ("#d56a36", "#277da8", "#26996b", "#8b60ac")))
    labels = {"A": "A: DAC actor / mixed V", "B": "B: DAC actor / policy V",
              "C": "C: policy actor / mixed V", "D": "D: policy actor / policy V"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    def finish(fig, filename):
        fig.savefig(out / filename, dpi=180, facecolor="white")
        plt.close(fig)
        print("SAVED", out / filename, flush=True)

    def line(ax, branch, x, y, **kwargs):
        ax.plot(x, y, color=colors[branch], label=labels[branch], lw=1.6, **kwargs)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    fig.subplots_adjust(top=.88, bottom=.13, hspace=.4, wspace=.23)
    fig.suptitle("Maze v4 steady / Bốn can thiệp entropy, cùng seed 43", weight="bold", fontsize=16)
    for b, r in data.items():
        x = np.array([h["step"] for h in r["logs"]]) / 1000
        line(axes[0, 0], b, x, [h["visited_cells"] for h in r["logs"]])
        line(axes[0, 1], b, np.arange(1, 21), r["novelty"])
        line(axes[1, 1], b, np.arange(1, 21), r["window_unique"])
    axes[0, 0].set_title("Số ô unique tích lũy")
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 1].set_title("Ô mới toàn run trong từng 1.000 bước")
    axes[1, 1].set_title("Ô khác nhau trong từng 1.000 bước, gồm cả ô cũ")
    room_colors = ["#5b8fb9", "#df9b50", "#63ad87", "#9e7dc0", "#9aa1a6"]
    axes[1, 0].imshow(np.stack([data[b]["rooms"] for b in "ABCD"]),
                       aspect="auto", interpolation="nearest", cmap=ListedColormap(room_colors),
                       vmin=-.5, vmax=4.5, extent=(0, 20, 3.5, -.5))
    axes[1, 0].set_yticks(range(4), list("ABCD"))
    axes[1, 0].set_title("Agent đang ở phòng nào?")
    axes[1, 0].legend(handles=[Patch(color=room_colors[i], label=label) for i, label in
                             ((0, "Start"), (2, "Phòng trên"), (4, "Khe cửa"))],
                       loc="lower right", fontsize=8, framealpha=.9)
    for ax in axes.flat:
        ax.set_xlim(0, 20)
        ax.set_xlabel("Bước môi trường (nghìn)")
        if ax is not axes[1, 0]:
            ax.set_ylim(bottom=0)
            curves.style(ax)
    fig.text(.06, .035, "Một run mỗi nhánh. Cả bốn cùng warm-up và mã nguồn; beta=1. Chỉ C qua phòng trên ở bước 2.047. Không run nào có reward.", fontsize=9)
    finish(fig, "coverage_and_rooms.png")

    counts = {b: np.bincount(r["cells"], minlength=10000).reshape(100, 100) for b, r in data.items()}
    np.savez_compressed(out / "heatmaps_20k.npz", **counts)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.5))
    fig.subplots_adjust(top=.9, bottom=.07, right=.86, hspace=.23)
    fig.suptitle("Lượt ghé từng ô sau 20k bước", weight="bold", fontsize=16)
    yy, xx = np.mgrid[:100, :100]
    in_gap_x = ((xx >= 17) & (xx < 23)) | ((xx >= 77) & (xx < 83))
    in_gap_y = ((yy >= 17) & (yy < 23)) | ((yy >= 77) & (yy < 83))
    walls = ((xx >= 48) & (xx < 53) & ~in_gap_y) | ((yy >= 48) & (yy < 53) & ~in_gap_x)
    norm = LogNorm(vmin=1, vmax=max(a.max() for a in counts.values()))
    heat = plt.get_cmap("hot").copy()
    heat.set_bad((0, 0, 0, 0))
    for ax, b in zip(axes.flat, "ABCD"):
        ax.set_facecolor("#050505")
        ax.imshow(np.ma.masked_where(~walls, walls), origin="lower", extent=(0, 100, 0, 100),
                  cmap=ListedColormap(["#84919a"]), vmin=0, vmax=1, interpolation="nearest")
        im = ax.imshow(np.ma.masked_where(counts[b] == 0, counts[b]), origin="lower",
                       extent=(0, 100, 0, 100), cmap=heat, norm=norm, interpolation="nearest")
        ax.scatter([75.5, 25.5], [25.5, 75.5], marker="x", color="#19d3df", s=30)
        ax.set_title(f"{labels[b]}\n{data[b]['summary']['visited_cells']:,} ô unique", fontsize=10)
        ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
    fig.colorbar(im, cax=fig.add_axes([.9, .19, .02, .58]), label="Số lượt ghé, cùng thang màu")
    finish(fig, "heatmaps_20k.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    fig.subplots_adjust(top=.85, bottom=.16, hspace=.4, wspace=.24)
    fig.suptitle("Tại cùng tọa độ (9.5, 7.5): ưu tiên lên hay xuống?", fontsize=15, weight="bold")
    for b, r in data.items():
        a = r["anchor"]
        line(axes[0, 0], b, a[:, 0] / 1000, a[:, 1])
        line(axes[0, 1], b, a[:, 0] / 1000, 100 * a[:, 5])
    axes[0, 0].set_title("Q(lên) − Q(xuống), action dài 0.85")
    axes[0, 0].axhline(0, color="#7e8d97", lw=.8)
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 1].set_title("Xác suất actor cho action có dy > 0")
    axes[0, 1].axhline(50, color="#7e8d97", lw=.8)
    axes[0, 1].set_ylim(0, 100)
    a = data["A"]["anchor"]
    for col, color, label in ((1, "#526b82", "Q"), (2, "#26996b", "−0.5 log_pi"),
                              (3, "#b66a2d", "+0.5 log_R"), (4, "#172b3a", "Tổng điểm actor")):
        axes[1, 0].plot(a[:, 0] / 1000, a[:, col], color=color, label=label)
    axes[1, 0].set_title("A: từng phần chênh điểm lên − xuống")
    axes[1, 0].legend(fontsize=8, frameon=False)
    for values, label, color in ((a[:, 4], "A hiện tại", colors["A"]),
                                  (a[:, 1] + a[:, 2], "Bỏ log_R, giữ hệ số 0.5", "#277da8"),
                                  (a[:, 1] + 2*a[:, 2], "Dùng log_pi hệ số 1, bỏ log_R", "#26996b")):
        axes[1, 1].plot(a[:, 0] / 1000, values, label=label, color=color)
    axes[1, 1].set_title("Chấm lại action trên chính actor/Q đã học của A")
    axes[1, 1].legend(fontsize=8, frameon=False)
    for ax in axes.flat:
        ax.set_xlim(1, 20); ax.set_xlabel("Bước môi trường (nghìn)")
        curves.style(ax)
    for ax in axes[1]:
        ax.axhline(0, color="#7e8d97", lw=.8)
    fig.text(.06, .075, "Dương: ưu tiên lên; âm: ưu tiên xuống. Điểm probe ở phòng start; C đã rời phòng này từ bước 2.047.", fontsize=9)
    fig.text(.06, .035, "Góc dưới phải chỉ chấm lại trên mạng A đã học, không phải kết quả train ablation mới. Xác suất dy>0 tính từ Gaussian; SAlpha giữ dấu.", fontsize=9)
    finish(fig, "actor_score_components.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    fig.subplots_adjust(top=.87, bottom=.12, hspace=.5, wspace=.24)
    fig.suptitle("Độ lớn gradient từng phần trên tham số actor", fontsize=16, weight="bold")
    for ax, (b, r) in zip(axes.flat, data.items()):
        logs = r["logs"][1:]
        x = np.array([h["step"] for h in logs]) / 1000
        parts = [("actor_q", "#526b82", "Q"), ("actor_pi", "#26996b", "log_pi")]
        if b in "AB":
            parts.append(("actor_ratio", "#b66a2d", "log_R"))
        for field, color, label in parts:
            y = np.array([h[f"gradient/{field}_norm"] for h in logs])
            ax.plot(x, np.where(y > 0, y, np.nan), color=color, label=label)
        ax.set_title(labels[b], fontsize=10)
        ax.set_yscale("log"); ax.set_xlim(1, 20); ax.set_xlabel("Bước môi trường (nghìn)")
        ax.legend(fontsize=8, frameon=False); curves.style(ax)
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.text(.06, .035, "Gradient trước optimizer Adam. C/D không dùng log_R trong actor; norm riêng lẻ không xác định hướng hay độ lớn bước cập nhật thực tế.", fontsize=9)
    finish(fig, "actor_gradients.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    fig.subplots_adjust(top=.87, bottom=.12, hspace=.34, wspace=.24)
    fig.suptitle("Entropy và tín hiệu R đang được dùng", fontsize=16, weight="bold")
    for b, r in data.items():
        logs = r["logs"][1:]
        x = np.array([h["step"] for h in logs]) / 1000
        line(axes[0, 0], b, x, [h["policy_entropy"] for h in logs])
        line(axes[0, 1], b, x, [h["value_entropy"] for h in logs])
        if b in "AC":
            line(axes[1, 0], b, x, [100*h["replay_clip_fraction"] for h in logs])
        if b in "AB":
            axes[1, 1].plot(x, [h["gradient/actor_q_actor_ratio_cosine"] for h in logs],
                              color=colors[b], label=f"{b}: Q với R")
            axes[1, 1].plot(x, [h["gradient/actor_pi_actor_ratio_cosine"] for h in logs],
                              color=colors[b], ls="--", label=f"{b}: log_pi với R")
    titles = ("Entropy policy trên minibatch replay", "Entropy được chọn để cộng vào target V",
              "% replay surprise bị clip ±2 (chỉ A/C dùng trong V)", "Cosine giữa gradient các phần loss actor")
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, fontsize=10); ax.set_xlim(1, 20)
        ax.set_xlabel("Bước môi trường (nghìn)"); curves.style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[1, 0].set_ylim(0, 100); axes[1, 0].legend(fontsize=8, frameon=False)
    axes[1, 1].set_ylim(-1.05, 1.05); axes[1, 1].axhline(0, color="#7e8d97", lw=.8)
    axes[1, 1].legend(fontsize=8, frameon=False)
    fig.text(.06, .035, "Cosine > 0: hai gradient loss cùng hướng trước Adam. C/D đổi cả hệ số log_pi 0.5 → 1 và bỏ log_R; chưa tách riêng hai thay đổi này.", fontsize=9)
    finish(fig, "entropy_and_ratio.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    fig.subplots_adjust(top=.87, bottom=.14, hspace=.4, wspace=.24)
    fig.suptitle("C phủ nhiều ô hơn nhưng có tiếp tục di chuyển không?", fontsize=16, weight="bold")
    for b, r in data.items():
        length = r["action_length"].reshape(20, 1000)
        line(axes[0, 0], b, np.arange(1, 21), length.mean(1))
        line(axes[0, 1], b, np.arange(1, 21), 100*(length < .01).mean(1))
    axes[0, 0].set_title("Độ dài action sau xử lý trung bình / 1k bước")
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_title("% bước dịch chuyển ít hơn 0.01 đơn vị")
    axes[0, 1].set_ylim(-2, 102)
    c = data["C"]
    x = np.arange(1, 20001) / 1000
    axes[1, 0].plot(x, c["positions"][:, 0], color="#277da8", label="x")
    axes[1, 0].plot(x, c["positions"][:, 1], color="#d56a36", label="y")
    axes[1, 0].set_title("C: tọa độ thật theo thời gian")
    axes[1, 0].legend(fontsize=8, frameon=False)
    axes[1, 1].plot(x[15000:], np.where(c["action_length"][15000:] > 0, c["action_length"][15000:], np.nan),
                     color=colors["C"], lw=.8)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("C: độ dài action thật từng bước, đoạn cuối")
    axes[1, 1].set_xlim(15, 20)
    for ax in axes.flat:
        if ax is not axes[1, 1]:
            ax.set_xlim(0, 20)
        ax.set_xlabel("Bước môi trường (nghìn)")
        curves.style(ax)
    mu, sigma = c["final_mean"][0], c["final_std"][0]
    inward = .5*math.erfc(mu/sigma/math.sqrt(2))
    print("C_FINAL_POLICY", "state", c["positions"][-1].tolist(), "mean", c["final_mean"].tolist(),
          "std", c["final_std"].tolist(), "P_dx_negative", inward,
          "mean_executed_length_last1000", float(c["action_length"][-1000:].mean()))
    fig.text(.06, .075, f"C cuối run tại (48, 91.84), sát vách đứng. Gaussian raw: mean_x={mu:.2f}, std_x={sigma:.2f}; P(dx<0)≈{inward:.1e}.", fontsize=9)
    fig.text(.06, .035, "Action lưu trong replay đã khớp dịch chuyển thật. Trong 1.000 bước cuối của C, độ dài trung bình chỉ khoảng 4.6e−15.", fontsize=9)
    finish(fig, "executed_motion.png")


def escape_events_data():
    manifest = json.loads((ROOT / "experiments/maze_custom_v4.json").read_text(encoding="utf-8"))
    records = curves.fetch(manifest, offline=True)
    runs, events = {}, []
    for spec in manifest["runs"]:
        if spec["mode"] != "steady":
            continue
        run = curves.load_and_validate(spec, records[spec["run_id"]])
        runs[spec["run_id"]] = run
        first = np.sort(np.unique(run["cells"], return_index=True)[1]) + 1
        run["first_visits"] = first
        for i in range(1, len(first)):
            step = int(first[i])
            gap = step - int(first[i-1]) - 1
            if gap < 5000 or step + 4999 > len(run["cells"]):
                continue
            added = int(np.searchsorted(first, step+5000, side="left") - i)
            if added < 100:
                continue
            nearby = [e for e in run["events"] if abs(e["step"]-step) <= 5000
                      and e["event"] in ("room_crossing", "target_hit")]
            logs = [h for h in run["logs"] if abs(h["step"]-step) <= 10000]
            extreme = any(abs(h.get(k, 0)) > 1e6 for h in logs
                          for k in ("temperature", "policy_entropy", "actor_loss", "critic_loss"))
            event = {"run_id": spec["run_id"], "model": spec["model"], "seed": spec["seed"],
                     "step": step, "gap": gap, "added": added,
                     "nearby_events": nearby, "extreme_values": extreme}
            events.append(event)
            print("ESCAPE", {**event, "nearby_events": [(e["event"], e["step"]-step) for e in nearby]}, flush=True)
    for model in ("sac", "dac"):
        group = [e for e in events if e["model"] == model and not e["extreme_values"]]
        print("ESCAPE_COUNTS", model, "events", len(group), "runs", len({e["run_id"] for e in group}), "of 10")
    return runs, events


def escape_events_report():
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    runs, events = escape_events_data()
    out = ROOT / "reports/maze_custom_v4/escape_events"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save_figure(fig, name):
        fig.savefig(out / name, dpi=180, facecolor="white")
        plt.close(fig)
        print("SAVED", out / name, flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(top=.8, bottom=.23, wspace=.12)
    fig.suptitle("Các lần coverage bật lại sau một đoạn phẳng", fontsize=16, weight="bold")
    fig.text(.07, .855, "Quy tắc: ≥5.000 bước liên tiếp không thêm ô, sau đó ≥100 ô mới trong 5.000 bước. Chỉ mode steady.", fontsize=10)
    for ax, model in zip(axes, ("sac", "dac")):
        for e in [e for e in events if e["model"] == model]:
            color = "#b53d40" if e["extreme_values"] else "#dc903b" if e["nearby_events"] else "#277da8"
            ax.scatter(e["step"]/1000, e["seed"], s=35+e["added"]*.22, color=color, alpha=.85)
            ax.annotate(str(e["added"]), (e["step"]/1000, e["seed"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_title("SAC v2" if model == "sac" else "DAC")
        ax.set_xlim(0, 150); ax.set_ylim(41.3, 51.8); ax.set_yticks(range(42, 52))
        ax.set_xlabel("Bước môi trường (nghìn)"); curves.style(ax)
    axes[0].set_ylabel("Seed")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c,l in
                        (("#277da8", "Không qua phòng/reward trong ±5k"),
                         ("#dc903b", "Có qua phòng/reward trong ±5k"),
                         ("#b53d40", "Có trị số >1e6 trong ±10k"))],
               loc="lower center", bbox_to_anchor=(.5, .07), ncol=3, frameon=False, fontsize=8)
    fig.text(.07, .025, "Số bên chấm là ô mới trong 5k bước tiếp theo. Đây là thống kê mô tả; mỗi seed có thể có nhiều lần bật lại.", fontsize=9)
    save_figure(fig, "escape_event_overview.png")

    cases = []
    for run_id in ("maze_521", "maze_523", "maze_524", "maze_534"):
        eligible = [e for e in events if e["run_id"] == run_id and not e["nearby_events"] and not e["extreme_values"]]
        assert eligible, run_id
        selected = min(eligible, key=lambda e: e["step"])
        first = runs[run_id]["first_visits"]
        new = first[(first >= selected["step"]) & (first < selected["step"]+5000)]
        count = int(np.ceil(.8*len(new)))
        i = int(np.argmin(new[count-1:]-new[:len(new)-count+1]))
        selected.update(dense_start=int(new[i]), dense_stop=int(new[i+count-1]), dense_count=count)
        print("DENSE_ESCAPE", run_id, selected["dense_start"], selected["dense_stop"], count, flush=True)
        cases.append(selected)
    fig, axes = plt.subplots(4, 3, figsize=(15, 12), sharex=True)
    fig.subplots_adjust(top=.9, bottom=.1, hspace=.5, wspace=.25)
    fig.suptitle("Trước và sau mốc bật: nhiệt độ có tăng trước không?", fontsize=16, weight="bold")
    for row, event in enumerate(cases):
        run = runs[event["run_id"]]
        t = event["step"]
        mask = [h for h in run["logs"] if t-10000 <= h["step"] <= t+5000]
        x = (np.array([h["step"] for h in mask])-t)/1000
        line_color = "#277da8" if event["model"] == "sac" else "#da7437"
        sample_steps = np.arange(t-10000, t+5001, 20)
        coverage = np.searchsorted(run["first_visits"], sample_steps, side="right")
        coverage -= coverage[0]
        axes[row, 0].plot((sample_steps-t)/1000, coverage, color=line_color)
        axes[row, 1].plot(x, [h["temperature"] for h in mask], color=line_color)
        axes[row, 1].set_yscale("log")
        axes[row, 2].plot(x, [h["policy_entropy"] for h in mask], color=line_color)
        if event["model"] == "sac":
            axes[row, 2].axhline(-2, color="#87939d", ls=":", label="H target = −2")
        axes[row, 0].set_ylabel(f"{event['model'].upper()} seed {event['seed']}\n+{event['added']} ô / 5k sau mốc", fontsize=9)
        for col, name in enumerate(("Ô mới so với đầu cửa sổ", "Temperature", "Policy entropy trên replay")):
            ax = axes[row, col]
            ax.set_title(name if row == 0 else f"Mốc {t:,} bước", fontsize=10)
            ax.axvline(0, color="#5b6570", ls="--", lw=.8)
            ax.set_xlim(-10, 5); curves.style(ax)
            if row == 3:
                ax.set_xlabel("Nghìn bước so với mốc bật")
    fig.text(.06, .045, "Mốc 0: ô mới đầu tiên sau đoạn phẳng. Cả bốn ví dụ không có reward/reset/qua phòng trong ±5k. Scalar được log mỗi 1k bước.", fontsize=9)
    fig.text(.06, .015, "DAC seed 45 là đối chiếu: temperature cố định bằng 1 nhưng vẫn bật lại. Entropy là trung bình minibatch, không phải riêng state đang đứng.", fontsize=9)
    save_figure(fig, "temperature_entropy_before_after.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    fig.subplots_adjust(top=.89, bottom=.1, hspace=.3, wspace=.2)
    fig.suptitle("Agent đổi vùng hoạt động như thế nào khi coverage bật?", fontsize=15, weight="bold")
    arrays = {}
    for ax, event in zip(axes.flat, cases):
        run, t = runs[event["run_id"]], event["step"]
        cells = run["cells"]
        xy = np.column_stack((cells % 100 + .5, cells // 100 + .5))
        previous = cells[t-5001:t-1]
        following = cells[t-1:t+4999]
        historical = np.bincount(cells[:t-1], minlength=10000).reshape(100,100)
        arrays[f"{event['run_id']}__before"] = np.bincount(previous, minlength=10000).reshape(100,100)
        arrays[f"{event['run_id']}__after"] = np.bincount(following, minlength=10000).reshape(100,100)
        ax.imshow(np.ma.masked_where(historical == 0, historical > 0), origin="lower", extent=(0,100,0,100),
                  cmap="Greys", vmin=0, vmax=3, interpolation="nearest", alpha=.35)
        for points, color, alpha in ((xy[t-5001:t-1], "#277da8", .28), (xy[t-1:t+4999], "#d97834", .55)):
            segments = np.stack((points[:-1], points[1:]), axis=1)
            ax.add_collection(LineCollection(segments, colors=color, linewidths=.55, alpha=alpha))
        new_steps = run["first_visits"][(run["first_visits"] >= t) & (run["first_visits"] < t+5000)]-1
        ax.scatter(xy[new_steps,0], xy[new_steps,1], color="#229668", s=4, alpha=.7)
        ax.scatter(*xy[t-1], color="#151e27", s=48, marker="*", zorder=5)
        ax.set_xlim(0,50); ax.set_ylim(0,50); ax.set_aspect("equal")
        ax.set_title(f"{event['model'].upper()} seed {event['seed']} / mốc {t:,}\nĐoạn phẳng {event['gap']:,} bước", fontsize=10)
        ax.set_xlabel("x, phòng start"); ax.set_ylabel("y")
    fig.legend(handles=[Line2D([],[],color=c,label=l) for c,l in
                        (("#277da8","5k trước"),("#d97834","5k sau"),("#229668","Ô mới trong 5k sau"))],
               loc="lower center", bbox_to_anchor=(.5,.035), ncol=3, frameon=False, fontsize=9)
    fig.text(.06,.01,"Nền xám: ô đã từng ghé trước mốc. Sao: ô mới đầu tiên sau đoạn phẳng. Tọa độ từ lưới 1×1, không đo được chuyển động nhỏ trong ô.",fontsize=8)
    np.savez_compressed(out/"event_heatmaps.npz",**arrays)
    save_figure(fig,"spatial_relocation.png")

    event = cases[0]
    run, t = runs[event["run_id"]], event["step"]
    rows = [h for h in run["logs"] if t-10000 <= h["step"] <= t+5000]
    x = (np.array([h["step"] for h in rows])-t)/1000
    xy = np.column_stack((run["cells"]%100+.5,run["cells"]//100+.5))
    center = xy[t-5001:t-1].mean(0)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    fig.subplots_adjust(top=.87,bottom=.16,hspace=.4,wspace=.27)
    fig.suptitle(f"SAC seed 42 / Đi ngược thời gian từ mốc {t:,}",fontsize=16,weight="bold")
    for ax,field,title in zip(axes.flat[:5],('visited_cells','temperature','policy_entropy','actor_loss','critic_loss'),
                             ('Coverage tích lũy','Temperature','Policy entropy','Actor loss','Critic loss')):
        ax.plot(x,[h[field] for h in rows],color="#277da8")
        ax.set_title(title)
        if field in ('temperature','critic_loss'):ax.set_yscale('log')
    segment=np.arange(t-10000,t+5000)
    distance=np.linalg.norm(xy[segment]-center,axis=1)
    axes[1,2].plot((segment+1-t)/1000,distance,color="#d97834",lw=.65)
    axes[1,2].set_title('Khoảng cách tới tâm vùng hay ghé trước mốc')
    for ax in axes.flat:
        ax.axvline(0,color="#5b6570",ls="--",lw=.8);ax.set_xlim(-10,5)
        ax.axvspan((event['dense_start']-t)/1000,(event['dense_stop']-t)/1000,color='#26996b',alpha=.12)
        ax.set_xlabel('Nghìn bước so với mốc bật');curves.style(ax)
    fig.text(.06,.085,f"Dải xanh: {event['dense_count']} / {event['added']} ô mới được tìm trong {event['dense_stop']-event['dense_start']+1} bước, từ {event['dense_start']:,} đến {event['dense_stop']:,}.",fontsize=9)
    fig.text(.06,.05,'Không có reward/reset/qua phòng quanh mốc. Tâm tham chiếu là trung bình tọa độ ô trong 5k bước trước mốc, không phải tâm do mô hình học.',fontsize=9)
    fig.text(.06,.015,'Chỉ có scalar mỗi 1k bước và lịch sử ô từng bước; không có checkpoint actor/Q ngay trước và sau để xác định nguyên nhân thay đổi policy.',fontsize=9)
    save_figure(fig,'sac42_learning_around_escape.png')


def multiscale_grid(side, free, offset=(0, 0)):
    y, x = np.mgrid[:100, :100]
    sx, sy = offset
    nx, ny = (99+sx)//side+1, (99+sy)//side+1
    lookup = (((y+sy)//side)*nx+(x+sx)//side).ravel()
    capacity = np.bincount(lookup[free.ravel()], minlength=nx*ny)
    return lookup, capacity, nx, ny


def multiscale_metrics(run):
    cells = run["cells"]
    initial = {"vertical": [[17,23],[77,83]], "horizontal": [[17,23],[77,83]]}
    free = ~curves.wall_mask(initial)
    for event in run["changes"]:
        free |= ~curves.wall_mask(event["door_openings"])
    assert free.ravel()[cells].all()
    times = np.arange(1000, 150001, 1000)
    fine_cumulative = run["cumulative"][times-1]
    fine_window = np.array([np.unique(v).size for v in cells.reshape(30,5000)])
    result = {}
    for side in (1,2,4,8,16):
        offsets = [(0,0)] if side == 1 else [(0,0),(side//2,0),(0,side//2),(side//2,side//2)]
        variants = []
        for offset in offsets:
            lookup, capacity, nx, ny = multiscale_grid(side, free, offset)
            ids = lookup[cells]
            unique, first = np.unique(ids, return_index=True)
            order = np.argsort(first)
            cumulative = np.searchsorted(first[order], times, side="left")
            covered_area = capacity[unique[order]].cumsum()[cumulative-1]
            hist = np.bincount(ids+np.repeat(np.arange(30)*nx*ny,5000),
                               minlength=30*nx*ny).reshape(30,-1)
            touched = hist > 0
            reuse = np.r_[np.nan, (hist[1:]*touched[:-1]).sum(1)/5000]
            late_counts = hist[20:].sum(0)
            sorted_late = np.sort(late_counts)[::-1]
            variants.append({
                "cumulative": cumulative.astype(float),
                "coverage": 100*cumulative/np.count_nonzero(capacity),
                "fill": 100*fine_cumulative/covered_area,
                "window_unique": touched.sum(1).astype(float),
                "window_fill": 100*fine_window/(touched@capacity),
                "top1": 100*hist.max(1)/5000,
                "reuse": 100*reuse,
                "boxes90": np.array(np.searchsorted(sorted_late.cumsum(),45000)+1,dtype=float),
            })
        result[side] = {field: np.mean([v[field] for v in variants],axis=0) for field in variants[0]}
        result[side]["offset_variants"] = variants
    np.testing.assert_array_equal(result[1]["cumulative"], fine_cumulative)
    np.testing.assert_array_equal(result[1]["window_unique"], fine_window)
    for side, row in result.items():
        assert np.all(np.diff(row["cumulative"]) >= 0)
        for key in ("coverage","fill","window_fill","top1"):
            assert np.all((row[key]>=0)&(row[key]<=100+1e-10)), (side,key)
        assert np.isnan(row["reuse"][0]) and np.isfinite(row["reuse"][1:]).all()
    return result, free


def multiscale_report():
    from matplotlib.colors import ListedColormap

    manifest = json.loads((ROOT/"experiments/maze_custom_v4.json").read_text(encoding="utf-8"))
    records = curves.fetch(manifest,offline=True)
    runs, exported = {}, {}
    scales = np.array([1,2,4,8,16])
    for spec in manifest["runs"]:
        run = curves.load_and_validate(spec,records[spec["run_id"]])
        run["multiscale"], run["available"] = multiscale_metrics(run)
        runs[spec["model"],spec["mode"],spec["seed"]] = run
        for side, metrics in run["multiscale"].items():
            for field, values in metrics.items():
                if field != "offset_variants":
                    exported[f"{spec['run_id']}__h{side}__{field}"] = values
    print("PASS 40 cached runs; nested unit-cell aggregation; walls/partial edge boxes corrected; no pooled-seed heatmaps")
    out = ROOT/"reports/maze_custom_v4/multiscale"
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False})

    def savefig(fig,name):
        fig.savefig(out/name,dpi=180,facecolor="white")
        plt.close(fig)
        print("SAVED",out/name,flush=True)

    def group_values(model,mode,side,field):
        return np.stack([runs[model,mode,seed]["multiscale"][side][field] for seed in SEEDS])

    def draw_band(ax,x,values,model,label=None):
        mean,sd=values.mean(0),values.std(0,ddof=1)
        ax.plot(x,mean,color=COLORS[model],label=label or LABELS[model],lw=1.7)
        ax.fill_between(x,np.maximum(0,mean-sd),mean+sd,color=COLORS[model],alpha=.13)

    note="Mean ± sample SD của 10 seed. Mỗi run lấy trung bình 4 gốc lưới (h≥2) để giảm ảnh hưởng đường chia ô."
    for field,title,filename in (
            ("cumulative","Số ô unique đã ghé tích lũy ở từng cỡ lưới","cumulative_coverage_by_scale.png"),
            ("window_unique","Số vùng được ghé trong từng cửa sổ 5k bước","window_activity_by_scale.png")):
        fig,axes=plt.subplots(2,5,figsize=(16,7),sharex=True,sharey="col")
        fig.subplots_adjust(top=.82,bottom=.16,wspace=.27,hspace=.38)
        fig.suptitle(title,fontsize=17,weight="bold")
        for row,mode in enumerate(MODES):
            for col,side in enumerate(scales):
                ax=axes[row,col]
                x=np.arange(1,151) if field=="cumulative" else np.arange(5,151,5)
                for model in MODELS:
                    draw_band(ax,x,group_values(model,mode,int(side),field),model)
                ax.set_title(f"{mode}\nÔ {side}×{side}",fontsize=10)
                ax.set_xlim(0,150);ax.set_ylim(bottom=0)
                if col==0:
                    ax.set_ylabel("Số ô unique đã ghé" if field=="cumulative" else "Số ô unique đã ghé / 5k")
                    ax.legend(fontsize=8,frameon=False)
                if row==1:ax.set_xlabel("Bước môi trường (nghìn)",fontsize=9)
                curves.style(ax)
        for col,side in enumerate(scales):
            upper = max(float(np.max(values.mean(0)+values.std(0,ddof=1)))
                        for mode in MODES for model in MODELS
                        for values in [group_values(model,mode,int(side),field)])
            axes[0,col].set_ylim(0,1.05*upper)
        fig.text(.045,.075,note,fontsize=9)
        fig.text(.045,.035,"Cùng một quỹ đạo được gom vào các cỡ lưới khác nhau. Mỗi ô được tính một lần trong khoảng đang xét.",fontsize=9)
        savefig(fig,filename)

    fig,axes=plt.subplots(2,2,figsize=(12.5,8))
    fig.subplots_adjust(top=.85,bottom=.16,hspace=.4,wspace=.25)
    fig.suptitle("150k bước: chạm bao nhiêu ô lớn và lấp đầy đến đâu?",fontsize=16,weight="bold")
    for row,mode in enumerate(MODES):
        for model in MODELS:
            coverage=np.stack([group_values(model,mode,int(h),"coverage")[:,-1] for h in scales],axis=1)
            fill=np.stack([group_values(model,mode,int(h),"fill")[:,-1] for h in scales[1:]],axis=1)
            draw_band(axes[row,0],scales,coverage,model)
            draw_band(axes[row,1],scales[1:],fill,model)
        axes[row,0].set_title(f"{mode}: % ô lớn khả dụng đã ghé")
        axes[row,1].set_title(f"{mode}: lấp đầy trong các ô lớn đã chạm")
        for ax in axes[row]:
            ax.set_xscale("log",base=2);ax.set_xticks(scales,labels=scales)
            ax.set_ylim(0,100);ax.set_xlabel("Cạnh ô lớn h");ax.set_ylabel("%")
            ax.legend(frameon=False,fontsize=9);curves.style(ax)
    fig.text(.055,.075,note,fontsize=9)
    fig.text(.055,.035,"Lấp đầy = số ô 1×1 đã ghé / số ô 1×1 khả dụng nằm trong các ô lớn đã chạm. h=1 luôn 100%, nên không vẽ ở cột phải.",fontsize=9)
    savefig(fig,"endpoint_coverage_and_fill.png")

    fig,axes=plt.subplots(2,2,figsize=(12.5,8))
    fig.subplots_adjust(top=.85,bottom=.16,hspace=.4,wspace=.25)
    fig.suptitle("100k–150k: có đổi vùng hoạt động hay lặp lại?",fontsize=16,weight="bold")
    for row,mode in enumerate(MODES):
        for model in MODELS:
            for col,field in enumerate(("top1","reuse")):
                values=np.stack([group_values(model,mode,int(h),field)[:,20:].mean(1) for h in scales],axis=1)
                draw_band(axes[row,col],scales,values,model)
        axes[row,0].set_title(f"{mode}: bước trong ô được ghé nhiều nhất / 5k")
        axes[row,1].set_title(f"{mode}: bước ở ô lớn đã ghé trong 5k trước")
        for ax in axes[row]:
            ax.set_xscale("log",base=2);ax.set_xticks(scales,labels=scales)
            ax.set_ylim(0,100);ax.set_xlabel("Cạnh ô lớn h");ax.set_ylabel("% số bước")
            ax.legend(frameon=False,fontsize=9);curves.style(ax)
    fig.text(.055,.075,note,fontsize=9)
    fig.text(.055,.035,"Hai chỉ số tính riêng trong từng cửa sổ 5k, rồi trung bình đoạn 100k–150k. Không suy ra mức lặp chỉ từ coverage tích lũy.",fontsize=9)
    savefig(fig,"late_concentration_and_reuse.png")

    cases=[("sac",42,32377),("sac",44,14548),("sac",45,28448),("dac",45,48714)]
    for model,seed,t in cases:
        r=runs[model,"steady",seed];cells=r["cells"]
        print("SCALE_ESCAPE",model,seed,t,flush=True)
        for h in scales:
            lookup,capacity,nx,ny=multiscale_grid(int(h),r["available"])
            ids=lookup[cells];pre=ids[t-5001:t-1];post=ids[t-1:t+4999]
            global_new=len(np.setdiff1d(np.unique(post),np.unique(ids[:t-1])))
            print("  h",int(h),"global_new",global_new,"active_before_after",len(np.unique(pre)),len(np.unique(post)),
                  "outside_recent_pct",round(100*float((~np.isin(post,np.unique(pre))).mean()),2))

    case=runs["sac","steady",42];t=32377
    fig,axes=plt.subplots(2,3,figsize=(12.5,8.5))
    fig.subplots_adjust(top=.84,bottom=.15,right=.87,hspace=.28,wspace=.2)
    fig.suptitle("SAC seed 42 / Cùng một cú bật nhìn bằng ba lưới",fontsize=16,weight="bold")
    density_max=0
    images=[]
    for row,(lo,hi,name) in enumerate(((t-5001,t-1,"5k trước mốc"),(t-1,t+4999,"5k sau mốc"))):
        part=case["cells"][lo:hi]
        exported[f"sac42_escape_{name}"]=np.bincount(part,minlength=10000).reshape(100,100)
        for col,h in enumerate((1,4,16)):
            lookup,capacity,nx,ny=multiscale_grid(h,case["available"])
            counts=np.bincount(lookup[part],minlength=nx*ny)
            density=np.divide(counts,capacity,out=np.zeros(len(counts),dtype=float),where=capacity>0).reshape(ny,nx)
            density_max=max(density_max,float(density.max()))
            images.append((axes[row,col],density,counts.reshape(ny,nx),h,nx,ny))
            axes[row,col].set_title(f"{name}, h={h}\n{np.count_nonzero(counts)} ô lớn được ghé",fontsize=10)
    cmap=plt.get_cmap("hot").copy();cmap.set_bad((0,0,0,0))
    for ax,density,counts,h,nx,ny in images:
        ax.set_facecolor("#050505")
        im=ax.imshow(np.ma.masked_where(counts==0,density),origin="lower",extent=(0,nx*h,0,ny*h),
                     cmap=cmap,norm=LogNorm(vmin=.05,vmax=density_max),interpolation="nearest")
        ax.imshow(np.ma.masked_where(case["available"],~case["available"]),origin="lower",extent=(0,100,0,100),
                  cmap=ListedColormap(["#909ba4"]),interpolation="nearest",vmin=0,vmax=1)
        if h>1:
            ax.set_xticks(np.arange(0,51,h),minor=True);ax.set_yticks(np.arange(0,51,h),minor=True)
            ax.grid(which="minor",color="#a0acb2",alpha=.3,lw=.5)
        ax.set_xlim(0,50);ax.set_ylim(0,50);ax.set_xticks([0,25,50]);ax.set_yticks([0,25,50])
    fig.colorbar(im,cax=fig.add_axes([.91,.25,.02,.42]),label="Lượt ghé / ô 1×1 khả dụng bên trong ô lớn")
    fig.text(.05,.085,"Gốc lưới (0,0), phóng phòng start. Mỗi hàng đúng 5.000 bước; ô tường và ô biên khuyết được loại khỏi diện tích chuẩn hóa.",fontsize=9)
    fig.text(.05,.04,"Sau mốc: +157 ô 1×1 nhưng +0 vùng 16×16 mới so với toàn lịch sử. Hoạt động gần đây đổi từ 1 sang 5 vùng 16×16.",fontsize=9)
    savefig(fig,"sac42_before_after_grids.png")
    exported["scales"]=scales
    np.savez_compressed(out/"multiscale_data.npz",**exported)
    for mode in MODES:
        for model in MODELS:
            for h in scales:
                g=[runs[model,mode,s]["multiscale"][int(h)] for s in SEEDS]
                print("MULTISCALE",model,mode,int(h),
                      {"N_final":round(float(np.mean([r["cumulative"][-1] for r in g])),3),
                       "fill_final_pct":round(float(np.mean([r["fill"][-1] for r in g])),3),
                       "active_boxes_5k_late":round(float(np.mean([r["window_unique"][20:].mean() for r in g])),3),
                       "top1_5k_late_pct":round(float(np.mean([r["top1"][20:].mean() for r in g])),3),
                       "reuse_5k_late_pct":round(float(np.mean([r["reuse"][20:].mean() for r in g])),3)},flush=True)


def plateau_diagnosis():
    import torch
    from dac_aes.action_processing import RefinedDACActor
    from dac_aes.networks import ActionValue

    torch.set_num_threads(1)
    torch.manual_seed(4302027)
    cache = ROOT/"results/wandb_cache/maze_v4_entropy_inspection"
    matches = [p.parent for p in cache.glob("*/run.json")
               if json.loads(p.read_text(encoding="utf-8")).get("branch") == "A"]
    assert len(matches) == 1
    folder = matches[0]
    cells = np.load(folder/"visited_cells.npy")
    free = ~curves.wall_mask({"vertical": [[17,23],[77,83]], "horizontal": [[17,23],[77,83]]})
    out = ROOT/"reports/maze_v4_entropy_inspection"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2,3,figsize=(13,8))
    fig.subplots_adjust(top=.84,bottom=.17,hspace=.43,wspace=.25)
    fig.suptitle("DAC gốc / Actor còn đi sang ô mới nếu ở rìa vùng đã ghé?",fontsize=16,weight="bold")
    exported = {}
    for col,step in enumerate((5000,10000,20000)):
        cp = torch.load(folder/f"checkpoint_{step:06d}.pt",map_location="cpu",weights_only=False)
        weights = cp["agent"]
        width = weights["actor"]["model.0.weight"].shape[0]
        actor = RefinedDACActor(width)
        actor.configure(cp["env"].make_action_processor())
        actor.load_state_dict(weights["actor"])
        actor.eval()
        nets = []
        for key in ("q1","q2","ratio"):
            net = ActionValue(width)
            net.load_state_dict(weights[key])
            net.eval()
            nets.append(net)
        counts = np.bincount(cells[:step],minlength=10000).reshape(100,100)
        unseen = (counts==0)&free
        near = np.zeros_like(unseen)
        near[1:] |= unseen[:-1]; near[:-1] |= unseen[1:]
        near[:,1:] |= unseen[:,:-1]; near[:,:-1] |= unseen[:,1:]
        frontier = (counts>0)&near&free
        history = cp["replay"][0]
        ij = np.clip(np.floor(history).astype(int),0,99)
        ids = ij[:,1]*100+ij[:,0]
        unique, index = np.unique(ids[::-1],return_index=True)
        positions = history[len(history)-1-index][frontier.ravel()[unique]]
        if len(positions)>48:
            positions = positions[np.linspace(0,len(positions)-1,48).astype(int)]
        groups = [("Rìa đã từng ghé",positions,"#d86c24"),
                  ("Vị trí trong 1k cuối",history[-1024:][::32],"#168ca9")]
        ax = axes[0,col]
        recent_counts = np.bincount(cells[step-1000:step],minlength=10000).reshape(100,100)
        cmap = plt.get_cmap("hot").copy(); cmap.set_bad("#050505")
        ax.imshow(np.ma.masked_where(recent_counts==0,recent_counts),origin="lower",extent=(0,100,0,100),
                  cmap=cmap,norm=LogNorm(vmin=1,vmax=1000),interpolation="nearest")
        for group,(label,points,color) in enumerate(groups):
            n, samples = len(points), 128
            with torch.no_grad():
                state = torch.tensor(points,dtype=torch.float64).repeat_interleave(samples,0)
                action,log_pi = actor.sample(state)
                q = torch.minimum(nets[0](state,action),nets[1](state,action))
                ratio = nets[2](state,action).sigmoid().clamp(1e-6,1-1e-6)
                terms = torch.cat((q,-.5*log_pi,.5*ratio.log()),1).numpy().reshape(n,samples,3)
                end = (state+action).numpy().reshape(n,samples,2)
            xy = np.clip(np.floor(end).astype(int),0,99)
            new = counts[xy[:,:,1],xy[:,:,0]]==0
            number_new = new.sum(1)
            differences = np.array([terms[i,new[i]].mean(0)-terms[i,~new[i]].mean(0)
                                    for i in range(n) if 4<=new[i].sum()<=samples-4])
            prefix = f"step{step}__{group}"
            exported[prefix+"__positions"] = points
            exported[prefix+"__new_actions_out_of_128"] = number_new
            exported[prefix+"__score_terms_Q_pi_R"] = terms
            exported[prefix+"__lands_in_new_cell"] = new
            exported[prefix+"__new_minus_old_score_terms"] = differences
            ax.scatter(points[:,0],points[:,1],s=9 if group==0 else 12,c=color,alpha=.8,label=label)
            bottom = axes[1,col]
            jitter = np.linspace(-.14,.14,n)
            bottom.scatter(group+jitter,number_new,color=color,s=12,alpha=.5)
            bottom.plot([group-.2,group+.2],[number_new.mean()]*2,color=color,lw=3)
            print("PLATEAU",step,label,"positions",n,"mean_new_actions_of_128",round(float(number_new.mean()),3),
                  "mean_Q",round(float(terms[:,:,0].mean()),3),flush=True)
        exported[f"step{step}__recent_counts"] = recent_counts
        ax.set_xlim(0,48);ax.set_ylim(0,48);ax.set_aspect("equal")
        ax.set_title(f"Checkpoint {step//1000}k / {np.count_nonzero(counts):,} ô unique")
        if col==0:ax.legend(loc="upper right",fontsize=8,framealpha=.8)
        bottom = axes[1,col]
        bottom.set_xticks([0,1],labels=["Rìa đã từng ghé","Vị trí trong 1k cuối"])
        bottom.set_ylim(-2,130);bottom.set_yticks([0,32,64,96,128]);curves.style(bottom)
        if col==0:bottom.set_ylabel("Số action đưa sang ô mới / 128 mẫu")
    fig.text(.05,.095,"Một run: inspect A = DAC nguyên bản, steady, seed 43. Nền: lượt ghé trong 1k bước trước checkpoint, cùng thang màu.",fontsize=9)
    fig.text(.05,.06,"Rìa: ô đã ghé cạnh ô chưa ghé. Probe dùng tọa độ thực từng lưu trong replay; lấy tối đa 48 ô rìa và 32 vị trí gần đây.",fontsize=9)
    fig.text(.05,.025,"Mỗi điểm dưới là một vị trí, gạch ngang là trung bình giữa các vị trí (không phải nhiều seed). Chỉ lấy mẫu actor đã lưu, không rollout/train.",fontsize=9)
    fig.savefig(out/"dac_plateau_diagnosis.png",dpi=180,facecolor="white")
    plt.close(fig)
    np.savez_compressed(out/"dac_plateau_diagnosis.npz",**exported)
    print("SAVED",out/"dac_plateau_diagnosis.png",flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description="Inspect visitation intensity from cached Maze v4 runs; no training.")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--skip-actor",action="store_true")
    parser.add_argument("--entropy-inspect", action="store_true", help="Plot the four cached entropy interventions")
    parser.add_argument("--escape-events", action="store_true", help="Inspect coverage bursts in unchanged steady SAC/DAC runs")
    parser.add_argument("--multiscale", action="store_true", help="Analyze cached Maze v4 visits at h=1,2,4,8,16")
    parser.add_argument("--plateau-inspect", action="store_true", help="Probe the original DAC A checkpoints without training")
    args=parser.parse_args()
    if args.plateau_inspect:
        plateau_diagnosis()
        return
    if args.multiscale:
        multiscale_report()
        return
    if args.escape_events:
        escape_events_report()
        return
    if args.entropy_inspect:
        entropy_inspection()
        return
    manifest=json.loads((ROOT/"experiments/maze_custom_v4.json").read_text(encoding="utf-8"))
    records=curves.fetch(manifest,offline=args.offline)
    runs={}
    for spec in manifest["runs"]:
        run=curves.load_and_validate(spec,records[spec["run_id"]]);inspect_windows(run)
        runs[spec["model"],spec["mode"],spec["seed"]]=run
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"text.color":"#243b4a","axes.labelcolor":"#243b4a","axes.titlecolor":"#243b4a"})
    print_findings(runs)
    intensity_curves(runs)
    recurrence(runs)
    seed48_curves(runs)
    spatial_maps(runs)
    if not args.skip_actor:
        actor_fields(runs)


if __name__=="__main__":
    main()
