"""Compact, step-indexed cell visits and reconstruction of visit heatmaps."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np


UNWRITTEN_CELL = np.iinfo(np.uint16).max


@contextmanager
def record_visits(path, total_steps, grid_shape):
    """Allocate a uint16 cell ID per step; keep unwritten steps distinguishable."""
    height, width = grid_shape
    if min(height, width, total_steps) < 1 or height * width > UNWRITTEN_CELL:
        raise ValueError("Visit history requires a positive grid with at most 65535 cells")
    cells = np.lib.format.open_memmap(path, mode="w+", dtype="<u2", shape=(total_steps,))
    cells[:] = UNWRITTEN_CELL
    cells.flush()
    try:
        yield cells
    finally:
        cells.flush()


def heatmap_at(run_dir, step=None, *, start_step=0):
    """Count visits after start_step through step (inclusive), indexed [y, x].

    step=None selects the last recorded step, including in interrupted runs.
    Step zero is the empty prefix; reset positions are not extra visits.
    """
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    history = metadata["visit_history"]
    height, width = history["grid_shape"]
    cells = np.load(run_dir / history["file"], mmap_mode="r", allow_pickle=False)
    if cells.ndim != 1 or cells.dtype != np.dtype("<u2"):
        raise ValueError("Expected a one-dimensional uint16 visit history")
    unwritten = cells == UNWRITTEN_CELL
    recorded_steps = int(unwritten.argmax()) if unwritten.any() else len(cells)
    if step is None:
        step = recorded_steps
    if not 0 <= start_step <= step <= recorded_steps:
        raise ValueError(f"Expected 0 <= start_step <= step <= {recorded_steps} recorded steps")
    selected = cells[start_step:step]
    if np.any(selected >= height * width):
        raise ValueError("Visit history contains a cell ID outside the grid")
    return np.bincount(selected, minlength=height * width).reshape(height, width)
