"""Build the paired run manifest and Kaggle sessions for maze custom v1."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("sac", "dac", "dac_dynamic_beta")
MODES = ("steady", "drift_random", "drift_fixed")
SEEDS = tuple(range(42, 48))


def main():
    path = ROOT / "kaggle/dac-aes.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    backup = ROOT / "tmp/custom_v1/notebook_before.ipynb"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    # Preserve the user's existing setup and authentication cells verbatim.
    setup = notebook["cells"][1:3]
    def cell(kind, text):
        result = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            result.update(execution_count=None, outputs=[])
        return result
    cells = [cell("markdown", "# Maze custom v1\n\n"
                  "54 run = 3 model × 3 mode × 6 seed (42–47). Mỗi run 150.000 step.\n"
                  "SAC v2; DAC alpha=0.5, beta=1; DAC dynamic beta alpha=0.5.\n"
                  "3 target ẩn, mỗi ô 1×1: thưởng +1 khi bước từ ngoài vào, cho ăn lại. "
                  "Đứng trong ô không cộng thêm. Episode 1.000 step, không kết thúc sớm vì reward.\n"
                  "steady: target cố định, cửa tĩnh; drift_random: random target mỗi episode và cửa drift; "
                  "drift_fixed: target cố định toàn run, cửa drift. Cửa A→B→A tại 50k/100k.\n"
                  "Giữ đúng một session hoạt động. Mỗi session gồm 6 run tuần tự, nối bằng &&.\n\n")]
    for existing in setup:
        existing["outputs"] = []
        existing["execution_count"] = None
    cells += setup
    cells.append(cell("markdown", "## Chọn một trong 9 session\n\n"
                      "Hiện bật session 1. Chạy xong thì comment session đó và bật session tiếp theo.\n"
                      "Mã run và session khớp tab `Maze custom v1` trong sổ thực nghiệm.\n\n"))
    runs = []
    session = 0
    for mode in MODES:
        for model in MODELS:
            session += 1
            commands = []
            first = 197 + len(runs)
            for seed in SEEDS:
                name = f"maze_{197 + len(runs)}"
                runs.append({"run_id": name, "model": model, "mode": mode, "seed": seed,
                             "session": session, "steps": 150000,
                             "target_mode": "episode" if mode == "drift_random" else "fixed",
                             "door_drift": mode != "steady",
                             "alpha": None if model == "sac" else 0.5,
                             "beta": 1 if model == "dac" else "auto"})
                commands.append(f"python train.py --config-name custom_v1 mode={mode} variant={model} "
                                f"seed={seed} wandb_cfg.run_name={name}")
            prefix = "!" if session == 1 else "# !"
            text = (f"# Session {session}/9: {model}, {mode}, seed 42–47, maze_{first}–maze_{first+5}\n"
                    + prefix + " && ".join(commands) + "\n")
            cells.append(cell("code", text))
    cells.append(cell("markdown", "Kết quả: `results/maze_custom_v1/<mode>/<variant>/seed_<seed>/`.\n"
                      "W&B group: `maze_custom_v1_<mode>`. Target/cửa theo episode nằm trong `episodes.jsonl`; "
                      "lượt ăn target nằm trong `events.jsonl`; lịch sử độ phủ nằm trong `visited_cells.npy`.\n"))
    notebook["cells"] = cells
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    manifest = ROOT / "experiments/maze_custom_v1.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps({"protocol": "maze_custom_v1", "runs": runs}, indent=2) + "\n")
    print(f"Prepared {len(runs)} runs in {session} sessions: maze_197–maze_250")


if __name__ == "__main__":
    main()
