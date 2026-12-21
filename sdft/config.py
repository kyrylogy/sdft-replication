"""Run configuration.

A run is described by one resolved config. `load_config` merges, in this order,
`configs/base.yaml`, the files listed under `extends:`, the experiment file and the `--set`
overrides. `stamp_run` writes the resolved config together with the commit of the code and
the library versions into `<run>/resolved_config.yaml`.

    python -m sdft.config configs/experiments/<name>.yaml     # print the resolved config
"""

from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIGS, REPO

BASE_CONFIG = CONFIGS / "base.yaml"

OBJECTIVES = {"sft", "sdft", "online_sft"}
TEACHERS = {"ema", "frozen", "none"}


# --- merge and overrides ---------------------------------------------------------------
def deep_merge(a: dict, b: dict) -> dict:
    """Merge two nested dicts. Values of `b` win, and lists are replaced as a whole."""
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    return yaml.safe_load(path.read_text()) or {}


def _resolve_extends(path: Path, seen: set) -> dict:
    """Merge the parents listed under `extends:` below the file itself."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular extends at {path}")
    seen.add(path)
    cfg = _read_yaml(path)
    parents = cfg.pop("extends", []) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for p in parents:
        parent = path.parent / p
        if not parent.exists():
            parent = CONFIGS / p
        merged = deep_merge(merged, _resolve_extends(parent, set(seen)))
    return deep_merge(merged, cfg)


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    """Set `cfg['train']['seed']` from the key `train.seed`."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"--set {dotted}: '{k}' is not a section")
    node[keys[-1]] = value


def parse_overrides(pairs: list[str]) -> dict:
    """Turn `['train.seed=1234', ...]` into a nested dict. Values are parsed as YAML."""
    out: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        try:
            value = yaml.safe_load(raw.strip())
        except yaml.YAMLError:
            value = raw.strip()
        set_dotted(out, key.strip(), value)
    return out


# --- load, validate, derive ------------------------------------------------------------
def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = deep_merge(_read_yaml(BASE_CONFIG), _resolve_extends(Path(path), set()))
    cfg = deep_merge(cfg, parse_overrides(overrides or []))
    _validate(cfg)
    _derive(cfg)
    return cfg


def _get(cfg: dict, dotted: str):
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or node.get(k) is None:
            return None
        node = node[k]
    return node


def _validate(cfg: dict) -> None:
    errors = [f"required config field missing: {f}"
              for f in ["experiment.name", "model.id", "model.scale", "method.objective",
                        "method.teacher", "train.learning_rate", "data.dataset", "data.stage"]
              if _get(cfg, f) is None]

    objective, teacher = _get(cfg, "method.objective"), _get(cfg, "method.teacher")
    stage = _get(cfg, "data.stage")

    if objective is not None and objective not in OBJECTIVES:
        errors.append(f"method.objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    if teacher is not None and teacher not in TEACHERS:
        errors.append(f"method.teacher must be one of {sorted(TEACHERS)}, got {teacher!r}")
    if _get(cfg, "method.tuning") != "lora":
        errors.append("method.tuning must be 'lora'")

    if objective == "sft" and teacher != "none":
        errors.append("method.teacher must be 'none' when objective=sft")
    if objective in {"sdft", "online_sft"} and teacher in {None, "none"}:
        errors.append(f"method.teacher must be ema or frozen when objective={objective}")
    # Only the inference engine can sample from the teacher.
    if objective == "online_sft" and not _get(cfg, "vllm.enabled"):
        errors.append("objective=online_sft requires vllm.enabled=true")

    if stage is not None and stage not in {1, 2}:
        errors.append(f"data.stage must be 1 or 2, got {stage!r}")
    if stage == 2 and not _get(cfg, "data.init_adapter"):
        errors.append("data.stage=2 requires data.init_adapter, the adapter of the stage-1 run")

    if errors:
        raise SystemExit("[config] invalid:\n  - " + "\n  - ".join(errors))


def _derive(cfg: dict) -> None:
    name, tag = cfg["experiment"]["name"], cfg["experiment"].get("tag")
    stem = f"{name}_{tag}" if tag else name
    output_root = cfg.get("runtime", {}).get("output_root", "runs")
    cfg["_derived"] = {**cfg.get("_derived", {}), "run_stem": stem, "run_name": stem,
                       "output_dir": str(REPO / output_root / stem), "repo": str(REPO)}


# --- run record ------------------------------------------------------------------------
def _git(*args) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


# What a run depends on. A change in one of these paths that is not committed makes the
# recorded commit a wrong description of the run.
GUARDED = ["sdft", "configs", "data", "run.sh", "run_all.sh", "pyproject.toml", "requirements.txt"]


def uncommitted_changes() -> list[str] | None:
    """Changed or untracked files of code, configs and data. None if git gives no answer."""
    status = _git("status", "--porcelain", "--", *GUARDED)
    return None if status is None else [line for line in status.splitlines() if line.strip()]


def require_committed_code(cfg: dict) -> None:
    """Stop a run that would not be described by a commit. `runtime.require_committed_code`
    turns the check off for smoke runs."""
    if not cfg.get("runtime", {}).get("require_committed_code", False):
        return
    changes = uncommitted_changes()
    if changes is None:
        raise SystemExit("[code] git gives no status for this folder, so the commit of the code "
                         "is unknown. Run from a clone of the repository.")
    if changes:
        raise SystemExit("[code] uncommitted changes to code, configs or data:\n  "
                         + "\n  ".join(changes[:20])
                         + "\nCommit them, or set runtime.require_committed_code=false for a test.")


def provenance() -> dict:
    libs = {}
    for m in ["torch", "transformers", "trl", "peft", "datasets", "accelerate", "vllm"]:
        try:
            libs[m] = str(getattr(importlib.import_module(m), "__version__", "?"))
        except Exception:
            libs[m] = None
    status = _git("status", "--porcelain")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_tag": _git("describe", "--tags", "--exact-match", "HEAD"),   # None if the commit has no tag
        "git_dirty": None if status is None else bool(status),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "libs": libs,
    }


def stamp_run(cfg: dict, output_dir: str | Path, extra: dict | None = None) -> Path:
    """Write the resolved config and the provenance of the run into `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {k: v for k, v in cfg.items() if k != "_derived"}
    record["_derived"] = cfg.get("_derived", {})
    record["_provenance"] = provenance()
    if extra:
        record["_run"] = extra
    record = json.loads(json.dumps(record, default=str))  # plain types only, for yaml.safe_dump
    out = output_dir / "resolved_config.yaml"
    out.write_text(yaml.safe_dump(record, sort_keys=False, default_flow_style=False))
    print(f"[stamp] wrote run record -> {out}")
    return out


def dump(cfg: dict) -> str:
    return yaml.safe_dump({k: v for k, v in cfg.items() if k != "_derived"},
                          sort_keys=False, default_flow_style=False)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Resolve and validate a config, then print it.")
    ap.add_argument("config")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    a = ap.parse_args()
    c = load_config(a.config, a.overrides)
    print(dump(c))
    print(f"# output_dir -> {c['_derived']['output_dir']}")
