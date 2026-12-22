"""Dán key vào API_KEY bên dưới, rồi chạy: python draft.py.

Cài nếu thiếu: python -m pip install wandb numpy matplotlib opencv-python
SAC: maze_17..maze_21 và maze_27..maze_51.
DAC: maze_22..maze_26 và maze_52..maze_76.
SAC_2018: maze_77..maze_106; DAC_dynamic_beta: maze_107..maze_136.
DAC_dynamic_alpha: maze_137..maze_166; DAC_dynamic_alpha_beta: maze_167..maze_196.
Mỗi mô hình lấy những run đã finished và đạt đủ số bước, tối đa 30 seed.
Run hoàn thành được cache trong results/draft/cache, lần sau chỉ tải run còn thiếu.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import wandb


API_KEY = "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"  # Dán W&B API key vào đây.
BASE_URL = "https://api.forge.coreweave.com"
PROJECT = "datndteam/DAC_AES"
GROUP = "maze4_steady"
MODEL_RUN_NAMES = {
    "SAC": [f"maze_{number}" for number in [*range(17, 22), *range(27, 52)]],
    "DAC": [f"maze_{number}" for number in [*range(22, 27), *range(52, 77)]],
    "SAC_2018": [f"maze_{number}" for number in range(77, 107)],
    "DAC_dynamic_beta": [f"maze_{number}" for number in range(107, 137)],
    "DAC_dynamic_alpha": [f"maze_{number}" for number in range(137, 167)],
    "DAC_dynamic_alpha_beta": [f"maze_{number}" for number in range(167, 197)],
}
SEEDS_PER_MODEL = 30
RUN_NAMES = [name for names in MODEL_RUN_NAMES.values() for name in names]
RUN_MODELS = {name: model for model, names in MODEL_RUN_NAMES.items() for name in names}
MODEL_COLORS = {"SAC": "#2474b5", "DAC": "#e78122", "SAC_2018": "#2a9d55",
                "DAC_dynamic_beta": "#9467bd", "DAC_dynamic_alpha": "#d94e5d",
                "DAC_dynamic_alpha_beta": "#159d9c"}
STEP_KEY = "env_step"
METRIC = "exploration/visited_cells"
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "draft"
EXPECTED_STEPS = 300000
REFRESH_CACHE = False  # Đổi thành True để tải lại dữ liệu đã cache.

# Variance trên số seed thực dùng: mean((x - mean)**2), chia cho n.
VAR_DDOF = 0
# Vùng mờ mặc định là mean ± sqrt(var), cùng đơn vị với visited_cells.
# Đặt "var" nếu muốn vẽ trực tiếp mean ± variance.
BAND = "std"


def cache_context():
    return {"version": 1, "base_url": BASE_URL, "project": PROJECT, "group": GROUP,
            "step_key": STEP_KEY, "metric": METRIC, "expected_steps": EXPECTED_STEPS}


def load_cache():
    histories = {}
    if REFRESH_CACHE:
        return histories
    for name in RUN_NAMES:
        path = OUTPUT_DIR / "cache" / f"{name}.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (data["context"] != cache_context() or data["run_name"] != name
                    or data["model"] != RUN_MODELS[name] or data["state"] != "finished"):
                raise ValueError("nguồn hoặc cấu hình cache không khớp")
            required = data["required_steps"]
            if not isinstance(required, int) or required < 1:
                raise ValueError("số bước yêu cầu không hợp lệ")
            history = {}
            for step, value in data["history"]:
                if (not isinstance(step, int) or step < 0 or step in history
                        or not math.isfinite(float(value))):
                    raise ValueError("lịch sử cache không hợp lệ")
                history[step] = float(value)
            if len(history) < 2 or max(history) < required:
                raise ValueError("cache chưa đủ bước")
            histories[name] = history
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            print(f"Bỏ cache {name}, sẽ tải lại: {error}", flush=True)
    for model, names in MODEL_RUN_NAMES.items():
        count = sum(name in histories for name in names)
        if count:
            print(f"Cache {model}: {count}/{SEEDS_PER_MODEL} seed, không tải lại lịch sử.", flush=True)
    return histories


def save_cache(run, history, required_steps):
    directory = OUTPUT_DIR / "cache"
    directory.mkdir(parents=True, exist_ok=True)
    data = {"context": cache_context(), "run_name": run.name, "run_id": run.id,
            "model": RUN_MODELS[run.name], "state": "finished",
            "seed": run.config.get("seed"), "required_steps": required_steps,
            "history": sorted(history.items())}
    path = directory / f"{run.name}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def select_runs(api, run_names=None):
    names = RUN_NAMES if run_names is None else list(run_names)
    if not names:
        return []
    wanted = set(names)
    filters = {"displayName": {"$in": names}, "state": "finished"}
    if GROUP:
        filters["group"] = GROUP
    latest = {}
    # Nếu trùng tên, lấy run finished tạo mới nhất trong group đã chọn.
    for run in api.runs(PROJECT, filters=filters, order="-created_at", per_page=50):
        if run.name in wanted and run.state == "finished":
            latest.setdefault(run.name, run)
        if len(latest) == len(names):
            break
    return [latest[name] for name in names if name in latest]


def read_history(run):
    records = {}
    # scan_history đọc toàn bộ lịch sử đã log, không lấy mẫu như history().
    for row in run.scan_history(keys=["_step", STEP_KEY, METRIC], page_size=1000, use_cache=False):
        try:
            step = float(row[STEP_KEY])
            value = float(row[METRIC])
            revision = int(row["_step"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(step) or not step.is_integer() or step < 0 or not math.isfinite(value):
            continue
        step = int(step)
        # Khi resume/log lặp env_step, giữ bản ghi có _step mới nhất.
        if step not in records or revision >= records[step][0]:
            records[step] = (revision, value)
    if not records:
        raise RuntimeError(f"{run.name} ({run.id}) không có lịch sử hợp lệ cho {METRIC}")
    return {step: value for step, (_, value) in records.items()}


def aggregate(histories):
    statistics = {}
    for model, expected in MODEL_RUN_NAMES.items():
        names = [name for name in expected if name in histories]
        if not names:
            print(f"{model}: 0/{SEEDS_PER_MODEL} seed hoàn thành, bỏ qua.", flush=True)
            continue
        # Ghép đúng step riêng từng mô hình; số seed không đổi dọc đường vẽ.
        common = set(histories[names[0]])
        for name in names[1:]:
            common.intersection_update(histories[name])
        if len(common) < 2:
            print(f"{model}: không đủ 2 env_step chung, bỏ qua.", flush=True)
            continue
        steps = np.array(sorted(common), dtype=np.int64)
        samples = np.array([[histories[name][int(step)] for step in steps] for name in names], dtype=np.float64)
        if not np.isfinite(samples).all():
            raise ValueError(f"{model}: dữ liệu chứa NaN hoặc infinity")
        variance = samples.var(axis=0, ddof=VAR_DDOF)
        statistics[model] = {"steps": steps, "run_names": names, "n_seeds": len(names),
                             "mean": samples.mean(axis=0), "var": variance, "std": np.sqrt(variance)}
    if not statistics:
        raise RuntimeError("Chưa có run hoàn thành với đủ dữ liệu hợp lệ để vẽ")
    return statistics


def render_plot(statistics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    if BAND not in {"std", "var"}:
        raise ValueError('BAND phải là "std" hoặc "var"')
    figure = Figure(figsize=(12, 7), dpi=120, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    for model, color in MODEL_COLORS.items():
        if model not in statistics:
            continue
        steps = statistics[model]["steps"]
        mean = statistics[model]["mean"]
        spread = statistics[model][BAND]
        axis.fill_between(steps, mean - spread, mean + spread, color=color, alpha=0.20, linewidth=0)
        count = statistics[model]["n_seeds"]
        axis.plot(steps, mean, color=color, linewidth=2.3, label=f"{model} mean ({count} seeds)")
    band_label = "1 standard deviation" if BAND == "std" else "variance"
    axis.set(title=f"Four-room maze: mean +/- {band_label}", xlabel="Environment steps", ylabel="Visited cells")
    axis.set_xlim(left=0, right=max(int(s["steps"][-1]) for s in statistics.values()))
    axis.set_ylim(bottom=0)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", frameon=True, fontsize=9)
    figure.tight_layout()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def save_statistics(path, histories, statistics):
    names = [name for name in RUN_NAMES if any(name in s["run_names"] for s in statistics.values())]
    columns = [STEP_KEY, *names,
               *(f"{model}_{metric}" for model in statistics for metric in ("n_seeds", "mean", "var", "std"))]
    steps = sorted({int(step) for s in statistics.values() for step in s["steps"]})
    indices = {model: {int(step): i for i, step in enumerate(s["steps"])} for model, s in statistics.items()}
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        for step in steps:
            row = [step, *(histories[name].get(step, "") for name in names)]
            for model, s in statistics.items():
                index = indices[model].get(step)
                row.extend(["", "", "", ""] if index is None else
                           [s["n_seeds"], *(s[metric][index] for metric in ("mean", "var", "std"))])
            writer.writerow(row)


def show_plot(image, cv2):
    window = "Maze exploration comparison - Q or Esc to close"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1200, 700)
    try:
        cv2.imshow(window, image)
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            try:
                visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if visible < 1:
                break
    finally:
        cv2.destroyAllWindows()


def main():
    import cv2

    histories = load_cache()
    pending = [name for name in RUN_NAMES if name not in histories]
    runs = []
    if pending:
        api_key = API_KEY.strip()
        if not api_key:
            raise RuntimeError("Dán W&B API key vào API_KEY ở đầu draft.py")
        api = wandb.Api(api_key=api_key, overrides={"base_url": BASE_URL}, timeout=60)
        runs = select_runs(api, pending)
    else:
        print("Đã cache đủ cả 6 mô hình: dùng dữ liệu local, không kết nối W&B.", flush=True)
    for run in runs:
        model = RUN_MODELS[run.name]
        try:
            history = read_history(run)
        except RuntimeError as error:
            print(f"Bỏ qua: {error}", flush=True)
            continue
        required_steps = int(run.config.get("training", {}).get("total_steps", EXPECTED_STEPS))
        if len(history) < 2 or max(history) < required_steps:
            print(f"Bỏ qua {run.name}: finished nhưng mới có {max(history)}/{required_steps} bước.", flush=True)
            continue
        histories[run.name] = history
        save_cache(run, history, required_steps)
        print(f"{model}: {run.name}, id={run.id}, seed={run.config.get('seed', '?')}, "
              f"{len(history)} điểm, env_step={min(history)}..{max(history)}", flush=True)

    statistics = aggregate(histories)
    for model, s in statistics.items():
        final = {metric: s[metric][-1] for metric in ("mean", "var", "std")}
        print(f"{model}: {s['n_seeds']}/{SEEDS_PER_MODEL} seed, {len(s['steps'])} điểm chung; "
              f"tại step {s['steps'][-1]}: mean={final['mean']:.3f}, var={final['var']:.3f}, std={final['std']:.3f}")

    image = cv2.cvtColor(render_plot(statistics), cv2.COLOR_RGBA2BGR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_statistics(OUTPUT_DIR / "stats_6models_available.csv", histories, statistics)
    plot_path = OUTPUT_DIR / f"mean_{BAND}_6models_available.png"
    if not cv2.imwrite(str(plot_path), image):
        raise OSError(f"Không ghi được ảnh: {plot_path}")
    print(f"Đã lưu CSV và ảnh vào {OUTPUT_DIR}")
    show_plot(image, cv2)


if __name__ == "__main__":
    main()
