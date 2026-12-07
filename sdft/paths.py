"""Locations inside the repository."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
DATA = REPO / "data"
RUNS = REPO / "runs"        # one folder per run, with adapters and checkpoints; not committed
RESULTS = REPO / "results"  # tables, figures and the records they are built from
