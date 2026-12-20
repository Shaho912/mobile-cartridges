#!/usr/bin/env python3
"""Do the bootstrap training questions cover the facts LongHealth asks about?

Bootstrap files do not record their source passage, so each bootstrap answer is located in
the record with the same matcher as sweep_answer_position.py. For every eval question whose
correct option was located, two coverage measures:

  near<W>  some bootstrap answer is located within W characters of the eval answer
  direct   one bootstrap question + answer holds >= 50% of the eval answer's content words

Then: where the bootstrap answers fall in the record (deciles), and per coverage group how
many questions each run gets right, with trained-only / untrained-only against <slots>_init.
CPU only; reads existing bootstrap and result.json files.

Usage:
    python scripts/sweep_bootstrap_coverage.py --config configs/size_sweep.yaml \\
        --tags s1024 s1024_mcq s1024_t8b s1024_t8b_lr1e-4_fs500
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from transformers import AutoTokenizer  # noqa: E402

from cartridges.benchmarks.text_benchmark import context_system_prompt  # noqa: E402
from cartridges.sweep.config import bootstrap_path, load_config, run_dir  # noqa: E402
from cartridges.sweep.longhealth import (  # noqa: E402
    eval_items,
    load_benchmark,
    patient_record,
    patient_text,
)
from sweep_answer_position import _hits, _words, locate  # noqa: E402

NEAR = (300, 1000)


def direct_overlap(answer: str, bootstrap: list[dict]) -> float:
    """Largest share of the answer's content words found in one bootstrap question + answer."""
    words = set(_words(answer))
    if not words:
        return 0.0
    return max((len(words & set(_words(f"{ex['question']} {ex['expected_answer']}"))) / len(words)
                for ex in bootstrap), default=0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/size_sweep.yaml")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--quant-dir", default="int4_g64")
    parser.add_argument("--slots", type=int, default=1024)
    parser.add_argument("--tags", nargs="+", default=["s1024"])
    parser.add_argument("--kv", default="bf16")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench = load_benchmark(cfg["benchmark_json"])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    init_tag = f"s{args.slots}_init"
    runs = ["closed_book", "full_context", init_tag, *args.tags]

    info: dict[str, dict] = {}            # eval question id -> position label + coverage flags
    deciles = Counter()
    boot_found = Counter()
    hits: dict[str, dict[str, bool]] = defaultdict(dict)
    for p in cfg["patients"]:
        record = patient_record(bench, p)
        text = patient_text(record)
        prompt = context_system_prompt(text)
        enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        cutoff = enc["offset_mapping"][args.slots - 1][1] - prompt.index(text)

        boot = json.loads(bootstrap_path(cfg, p).read_text(encoding="utf-8"))["examples"]
        boot_pos = []
        for ex in boot:
            pos, how = locate(ex["expected_answer"], text)
            boot_found[how] += 1
            if pos is not None:
                boot_pos.append(pos)
                deciles[min(9, pos * 10 // len(text))] += 1
        in_prefix = sum(pos < cutoff for pos in boot_pos)
        print(f"lh_p{p:02d}: {len(boot)} bootstrap questions, {len(boot_pos)} located, "
              f"{in_prefix} inside the first {args.slots} tokens")

        for item in eval_items(record, p, cfg["questions_per_patient"]):
            pos, _ = locate(item["correct_text"], text)
            if pos is None:
                continue
            gap = min((abs(b - pos) for b in boot_pos), default=None)
            info[item["id"]] = {
                "label": "prefix" if pos < cutoff else "later",
                **{f"near{w}": gap is not None and gap <= w for w in NEAR},
                "direct": direct_overlap(item["correct_text"], boot) >= 0.5,
            }
        for run in runs:
            kv = {"closed_book": "none"}.get(run, "bf16" if run == "full_context" else args.kv)
            h = _hits(run_dir(cfg, args.model, args.quant_dir, run, p) / "result.json", kv)
            if h is None:
                print(f"  missing {run} (KV {kv}) for lh_p{p:02d}")
                continue
            hits[run].update(h)

    total = sum(deciles.values())
    print(f"\nbootstrap answers found: {dict(boot_found)}")
    print("located bootstrap answers by record decile (0 = start): "
          + " ".join(f"{d}:{deciles[d] / total:.0%}" for d in range(10)))

    flags = ["direct", *(f"near{w}" for w in NEAR)]
    print("\nCoverage of located eval answers:\n")
    print("| position | n | " + " | ".join(flags) + " |")
    print("|---|---|" + "---|" * len(flags))
    for lab in ("prefix", "later"):
        qs = [v for v in info.values() if v["label"] == lab]
        print(f"| {lab} | {len(qs)} | " + " | ".join(str(sum(v[f] for v in qs)) for f in flags)
              + " |")

    ref = hits[init_tag]
    for flag in ("direct", "near300"):
        print(f"\nLater-in-record questions split by {flag} coverage, correct per run "
              f"(trained-only / untrained-only vs {init_tag}):\n")
        groups = {g: [q for q, v in info.items() if v["label"] == "later" and v[flag] == g]
                  for g in (True, False)}
        print(f"| run | covered (n={len(groups[True])}) | not covered (n={len(groups[False])}) |")
        print("|---|---|---|")
        for run in runs:
            if not hits[run]:
                continue
            cells = []
            for g in (True, False):
                qs = [q for q in groups[g] if q in hits[run]]
                cell = str(sum(hits[run][q] for q in qs))
                if run in args.tags and ref:
                    win = sum(hits[run][q] and not ref.get(q, False) for q in qs)
                    loss = sum(ref.get(q, False) and not hits[run][q] for q in qs)
                    cell += f" (+{win} / -{loss})"
                cells.append(cell)
            print(f"| {run} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
