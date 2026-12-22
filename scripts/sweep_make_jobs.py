#!/usr/bin/env python3
"""Expand configs/size_sweep.yaml into a SLURM array manifest (one sweep_run.py call per line).

"max" slot runs are resolved here, per model x quantization x KV precision x patient:
the largest slot count with weights + cartridge KV <= budget, capped at the length of that
patient's record (prefix initialization cannot use more slots than the record has tokens).
Configurations whose weights alone exceed the budget get no max run.

Usage:
    python scripts/sweep_make_jobs.py --config configs/size_sweep.yaml
    sbatch --array=0-<N-1>%8 slurm/size_sweep_array.sbatch
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from cartridges.benchmarks.text_benchmark import context_system_prompt  # noqa: E402
from cartridges.sweep.budget import max_slots_under_budget  # noqa: E402
from cartridges.sweep.config import load_config  # noqa: E402
from cartridges.sweep.longhealth import load_benchmark, patient_record, patient_text  # noqa: E402
from cartridges.sweep.models import PromptAdapter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/size_sweep.yaml")
    parser.add_argument("--models", nargs="*", default=None, help="Restrict to these model ids.")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--untrained-only", action="store_true",
                        help="Cartridges are the prefix KV only (0 steps, tag suffix _prefix); "
                             "no teacher pass and no trained cartridge runs.")
    parser.add_argument("--name", default="manifest",
                        help="Manifest file stem under <output_root>/jobs/.")
    parser.add_argument("--patients", type=int, nargs="+", default=None,
                        help="Override the config's patient list.")
    parser.add_argument("--quant-variants", nargs="+", default=None, metavar="QUANT[:GROUP]",
                        help="Keep only these (e.g. int4:64 bf16).")
    parser.add_argument("--slots", type=int, nargs="+", default=None,
                        help="Override every model's fixed slot list (max-slot runs unchanged).")
    parser.add_argument("--prefix-suffixes", nargs="+", default=[], choices=["truncated",
                        "truncated_hint"],
                        help="With --untrained-only: also run each prefix cartridge with each "
                             "suffix (tag ..._prefix_<suffix>).")
    args = parser.parse_args()
    if args.prefix_suffixes and not args.untrained_only:
        parser.error("--prefix-suffixes needs --untrained-only")

    cfg = load_config(args.config)
    if args.patients:
        cfg["patients"] = args.patients
    keep = None
    if args.quant_variants:
        keep = {(v.split(":")[0], int(v.split(":")[1]) if ":" in v else None)
                for v in args.quant_variants}
    bench = load_benchmark(cfg["benchmark_json"])
    texts = {p: patient_text(patient_record(bench, p)) for p in cfg["patients"]}
    gs = cfg["quant_group_size"]
    jobs: list[dict] = []
    skipped: list[str] = []

    for spec in cfg["models"]:
        model_id = spec["id"]
        if args.models and model_id not in args.models:
            continue
        adapter = PromptAdapter(AutoTokenizer.from_pretrained(model_id), model_id)
        doc_tokens = {
            p: adapter.num_text_tokens(adapter.init_text(context_system_prompt(t)))
            for p, t in texts.items()
        }
        kv_eval = spec["kv_eval"]
        extra = spec.get("extra_group_sizes") or {}
        variants = [(q, gs) for q in spec["quants"]]
        variants += [(q, g) for q, sizes in extra.items() for g in sizes if g != gs]
        if keep is not None:
            variants = [(q, g) for q, g in variants
                        if (q, None if q == "bf16" else g) in keep or (q, None) in keep]
        slot_list = args.slots or spec["slots"]
        suffix_jobs = [""] + [f"_{s}" for s in args.prefix_suffixes]
        for quant, group in variants:
            for p in cfg["patients"]:
                common = {"model": model_id, "quant": quant, "patient": p,
                          "group_size": None if quant == "bf16" else group}
                for mode in spec["modes"]:
                    jobs.append({**common, "mode": mode})
                for slots in slot_list:
                    if slots > doc_tokens[p]:
                        continue  # prefix init cannot use more slots than the record has
                    if not args.untrained_only:
                        jobs.append({**common, "mode": "cartridge", "slots": slots,
                                     "slot_tag": f"s{slots}", "kv_eval": kv_eval})
                    if args.untrained_only:
                        for sfx in suffix_jobs:
                            jobs.append({**common, "mode": "cartridge", "slots": slots,
                                         "slot_tag": f"s{slots}_prefix{sfx}", "kv_eval": kv_eval,
                                         "train_steps": 0, "prefix_suffix": sfx[1:] or None})
                    elif cfg["train"].get("init_baseline"):
                        jobs.append({**common, "mode": "cartridge", "slots": slots,
                                     "slot_tag": f"s{slots}_init", "kv_eval": kv_eval,
                                     "train_steps": 1})
                for kv in spec["max_slots_kv"]:
                    m = max_slots_under_budget(model_id, quant, group, kv, cfg["budget_mb"],
                                               doc_tokens[p])
                    if m["weights_over_budget"]:
                        if p == cfg["patients"][0]:
                            label = quant if quant == "bf16" else f"{quant} g{group}"
                            skipped.append(f"{model_id} {label}: weights "
                                           f"{m['weight_bytes'] / 1e6:.0f} MB >= budget, "
                                           f"no max-slot run ({kv} KV)")
                        continue
                    if not args.untrained_only:
                        jobs.append({**common, "mode": "cartridge", "slots": m["slots"],
                                     "slot_tag": f"max_{kv}kv", "kv_eval": kv_eval,
                                     "max_binding": m["binding"]})
                        continue
                    for sfx in suffix_jobs:
                        jobs.append({**common, "mode": "cartridge", "slots": m["slots"],
                                     "slot_tag": f"max_{kv}kv_prefix{sfx}", "kv_eval": kv_eval,
                                     "max_binding": m["binding"], "train_steps": 0,
                                     "prefix_suffix": sfx[1:] or None})

    jobs_dir = cfg["output_root"] / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (cfg["output_root"] / "slurm").mkdir(parents=True, exist_ok=True)
    lines = []
    for j in jobs:
        parts = ["--model", j["model"], "--quant", j["quant"], "--mode", j["mode"],
                 "--patient", str(j["patient"])]
        if j["group_size"]:
            parts += ["--quant-group-size", str(j["group_size"])]
        if j.get("train_steps") is not None:
            parts += ["--train-steps", str(j["train_steps"])]
        if j.get("prefix_suffix"):
            parts += ["--prefix-suffix", j["prefix_suffix"]]
        if j["mode"] == "cartridge":
            parts += ["--slots", str(j["slots"]), "--slot-tag", j["slot_tag"],
                      "--kv-eval", *j["kv_eval"]]
        lines.append(" ".join(parts))
    (jobs_dir / f"{args.name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (jobs_dir / f"{args.name}.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    for note in skipped:
        print(f"note: {note}")
    for j in jobs:
        if j.get("slot_tag", "").startswith("max"):
            g = f" g{j['group_size']}" if j["group_size"] else ""
            print(f"max slots: {j['model']} {j['quant']}{g} {j['slot_tag']} p{j['patient']:02d} -> "
                  f"{j['slots']} ({j['max_binding']})")
    print(f"\n{len(jobs)} jobs -> {jobs_dir / f'{args.name}.txt'}")
    print(f"sbatch --array=0-{len(jobs) - 1}%{args.concurrency} slurm/size_sweep_array.sbatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
