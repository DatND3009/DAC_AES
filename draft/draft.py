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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description="Inspect visitation intensity from cached Maze v4 runs; no training.")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--skip-actor",action="store_true")
    args=parser.parse_args()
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
