"""Render the actual environment geometry, hidden targets and door schedules."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np

from dac_aes.environments import MazeCustomV1


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    titles = ("A: 0–50k steps", "B: 50k–100k steps", "A: 100k–150k steps")
    env = MazeCustomV1(door_drift=True)
    for phase, (ax, title) in enumerate(zip(axes, titles)):
        env._set_grid(env.DOOR_LAYOUTS[phase])
        ax.imshow(env.obstacle_mask, origin="lower", extent=(0, 100, 0, 100),
                  cmap=ListedColormap(["#f5f7fa", "#344459"]), vmin=0, vmax=1, interpolation="nearest")
        for i, (x, y) in enumerate(env.fixed_targets):
            ax.add_patch(Rectangle((x, y), 1, 1, color="#df7c24"))
            ax.scatter(x + .5, y + .5, s=125, facecolors="none", edgecolors="#df7c24", linewidths=1.5)
            ax.annotate(f"G{i+1} ({x},{y})", (x+.5, y+.5), xytext=(7, 9), textcoords="offset points", fontsize=9)
        ax.scatter(.5, .5, marker="*", s=130, color="#257e62", zorder=4, clip_on=False)
        ax.text(4, 5, "Start (0.5,0.5)", fontsize=9, color="#257e62")
        ax.text(76, 76, "No target", ha="center", color="#697586", fontsize=10)
        for low, high in env.DOOR_LAYOUTS[phase]:
            ax.add_patch(Rectangle((48, low), 5, high-low, facecolor="#69b9d1", alpha=.5))
            ax.add_patch(Rectangle((low, 48), high-low, 5, facecolor="#69b9d1", alpha=.5))
        ax.set(title=title, xlabel="x", ylabel="y", xlim=(0, 100), ylim=(0, 100), aspect="equal")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
    fig.suptitle("Maze custom v1 — three hidden 1×1 targets, four moving doorways", fontsize=15)
    fig.supxlabel("steady: panel A throughout  |  drift_fixed: A → B → A  |  drift_random: same doors, targets resampled each episode\n"
                  "+1 on entry; staying gives 0; leaving and re-entering gives +1. Targets are shown for the researcher only.", fontsize=10)
    output = Path(__file__).resolve().parents[1] / "docs/maze_custom_v1.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    env.close()
    print(output)


if __name__ == "__main__":
    main()
