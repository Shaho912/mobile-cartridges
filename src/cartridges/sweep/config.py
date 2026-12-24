"""Sweep config loading and run-directory layout."""

from __future__ import annotations

from pathlib import Path

import yaml

from cartridges.sweep.models import model_slug


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["benchmark_json"] = str(Path(cfg["benchmark_json"]).expanduser())
    cfg["output_root"] = Path(cfg["output_root"]).expanduser()
    return cfg


def run_dir(cfg: dict, model_id: str, quant: str, tag: str, patient: int) -> Path:
    return cfg["output_root"] / "runs" / model_slug(model_id) / quant / tag / f"lh_p{patient:02d}"


def bootstrap_tag(cfg: dict) -> str:
    """Names the bootstrap set; the original (in-order, 120 questions) set has no tag."""
    boot = cfg["bootstrap"]
    if not boot.get("spread"):
        return ""
    return f"spread_n{boot['count']}"


def bootstrap_path(cfg: dict, patient: int) -> Path:
    root = cfg["output_root"] / "bootstrap"
    tag = bootstrap_tag(cfg)
    return (root / tag if tag else root) / f"lh_p{patient:02d}.json"


def summary_path(cfg: dict, summarizer: str, model_id: str, patient: int, slots: int) -> Path:
    """Record summary written by ``summarizer`` to fit a ``slots``-token cartridge of ``model_id``."""
    return (cfg["output_root"] / "summaries" / model_slug(summarizer) / model_slug(model_id)
            / f"lh_p{patient:02d}_s{slots}.json")


def supervision_path(cfg: dict, model_id: str, quant: str, patient: int) -> Path:
    group = f"_g{cfg['quant_group_size']}" if quant != "bf16" else ""
    tag = bootstrap_tag(cfg)
    fmt = cfg["train"].get("target_format", "qa")
    teacher = cfg["teacher"] if cfg["teacher"] == "self" else model_slug(cfg["teacher"])
    name = (f"{quant}{group}_teacher-{teacher}" + (f"_{tag}" if tag else "")
            + (f"_{fmt}" if fmt != "qa" else ""))
    return cfg["output_root"] / "supervision" / model_slug(model_id) / name / f"lh_p{patient:02d}.jsonl"
