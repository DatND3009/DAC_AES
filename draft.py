"""Dán key vào API_KEY bên dưới, rồi chạy: python draft.py.

Cài nếu thiếu: python -m pip install wandb numpy matplotlib opencv-python
SAC: maze_17..maze_21 và maze_27..maze_51.
DAC: maze_22..maze_26 và maze_52..maze_76.
SAC_2018: maze_77..maze_106 (30 seed mỗi mô hình, tổng cộng 90 run).
"""

import csv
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
}
SEEDS_PER_MODEL = 30
RUN_NAMES = [name for names in MODEL_RUN_NAMES.values() for name in names]
RUN_MODELS = {name: model for model, names in MODEL_RUN_NAMES.items() for name in names}
MODEL_COLORS = {"SAC": "#2474b5", "DAC": "#e78122", "SAC_2018": "#2a9d55"}
STEP_KEY = "env_step"
METRIC = "exploration/visited_cells"
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "draft"

# Variance trên 30 seed: mean((x - mean)**2), chia cho 30.
VAR_DDOF = 0
# Vùng mờ mặc định là mean ± sqrt(var), cùng đơn vị với visited_cells.
# Đặt "var" nếu muốn vẽ trực tiếp mean ± variance.
BAND = "std"


def select_runs(api):
    filters = {"displayName": {"$in": RUN_NAMES}}
    if GROUP:
        filters["group"] = GROUP
    latest = {}
    # Nếu trùng tên, lấy run tạo mới nhất trong group đã chọn.
    for run in api.runs(PROJECT, filters=filters, order="-created_at", per_page=50):
        if run.name in RUN_NAMES:
            latest.setdefault(run.name, run)
        if len(latest) == len(RUN_NAMES):
            break
    missing = [name for name in RUN_NAMES if name not in latest]
    if missing:
        raise RuntimeError(f"Không tìm đủ run trong {PROJECT}, group={GROUP!r}: {', '.join(missing)}")
    return [latest[name] for name in RUN_NAMES]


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
    if len(histories) != len(RUN_NAMES):
        raise ValueError("Cần đúng 90 run: 30 SAC, 30 DAC và 30 SAC_2018")
    common = set(histories[0])
    for history in histories[1:]:
        common.intersection_update(history)
    if len(common) < 2:
        raise RuntimeError("Không có đủ ít nhất 2 env_step chung giữa cả 90 run để vẽ")
    steps = np.array(sorted(common), dtype=np.int64)
    values = np.array([[history[int(step)] for step in steps] for history in histories], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Dữ liệu chứa NaN hoặc infinity")
    statistics = {}
    for model, names in MODEL_RUN_NAMES.items():
        samples = values[[RUN_NAMES.index(name) for name in names]]
        variance = samples.var(axis=0, ddof=VAR_DDOF)
        statistics[model] = {"mean": samples.mean(axis=0), "var": variance, "std": np.sqrt(variance)}
    return steps, values, statistics


def render_plot(steps, statistics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    if BAND not in {"std", "var"}:
        raise ValueError('BAND phải là "std" hoặc "var"')
    figure = Figure(figsize=(12, 7), dpi=120, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    for model, color in MODEL_COLORS.items():
        mean = statistics[model]["mean"]
        spread = statistics[model][BAND]
        axis.fill_between(steps, mean - spread, mean + spread, color=color, alpha=0.20, linewidth=0)
        axis.plot(steps, mean, color=color, linewidth=2.3, label=f"{model} mean ({SEEDS_PER_MODEL} seeds)")
    band_label = "1 standard deviation" if BAND == "std" else "variance"
    axis.set(title=f"Four-room maze: mean +/- {band_label}", xlabel="Environment steps", ylabel="Visited cells")
    axis.set_xlim(left=0, right=int(steps[-1]))
    axis.set_ylim(bottom=0)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", frameon=True)
    figure.tight_layout()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def save_statistics(path, steps, values, statistics):
    columns = [STEP_KEY, *RUN_NAMES,
               *(f"{model}_{metric}" for model in MODEL_RUN_NAMES for metric in ("mean", "var", "std"))]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        for index, step in enumerate(steps):
            row = [int(step), *values[:, index]]
            for model in MODEL_RUN_NAMES:
                row.extend(statistics[model][metric][index] for metric in ("mean", "var", "std"))
            writer.writerow(row)


def show_plot(image, cv2):
    window = "SAC vs DAC vs SAC_2018 - Q or Esc to close"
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

    api_key = API_KEY.strip()
    if not api_key:
        raise RuntimeError("Dán W&B API key vào API_KEY ở đầu draft.py")
    api = wandb.Api(api_key=api_key, overrides={"base_url": BASE_URL}, timeout=60)
    runs = select_runs(api)
    histories = []
    for run in runs:
        model = RUN_MODELS[run.name]
        history = read_history(run)
        histories.append(history)
        print(f"{model}: {run.name}, id={run.id}, seed={run.config.get('seed', '?')}, "
              f"{len(history)} điểm, env_step={min(history)}..{max(history)}", flush=True)

    steps, values, statistics = aggregate(histories)
    print(f"Ghép đúng env_step: {len(steps)} điểm chung, {steps[0]}..{steps[-1]}; {SEEDS_PER_MODEL} seed/mô hình.")
    for model in MODEL_RUN_NAMES:
        final = {metric: statistics[model][metric][-1] for metric in ("mean", "var", "std")}
        print(f"{model} tại step {steps[-1]}: mean={final['mean']:.3f}, var={final['var']:.3f}, std={final['std']:.3f}")

    image = cv2.cvtColor(render_plot(steps, statistics), cv2.COLOR_RGBA2BGR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_statistics(OUTPUT_DIR / f"stats_{SEEDS_PER_MODEL}seeds_3models.csv", steps, values, statistics)
    plot_path = OUTPUT_DIR / f"mean_{BAND}_{SEEDS_PER_MODEL}seeds_3models.png"
    if not cv2.imwrite(str(plot_path), image):
        raise OSError(f"Không ghi được ảnh: {plot_path}")
    print(f"Đã lưu CSV và ảnh vào {OUTPUT_DIR}")
    show_plot(image, cv2)


if __name__ == "__main__":
    main()
