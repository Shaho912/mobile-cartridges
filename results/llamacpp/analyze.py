"""Summarize llama.cpp GGUF runs against the HF fake-quant results (paired sign tests).

Inputs in this directory:
  results.jsonl  per-question rows from scripts/llamacpp_eval.py (all runs)
  hf_hits.json   per-question choice_hit of the HF fake-int4 runs (Qwen3-0.6B int4 g64,
                 s512 int8 KV), exported from outputs/size_sweep on the cluster

    python results/llamacpp/analyze.py
"""
import json
import statistics as st
from math import comb
from pathlib import Path

D = Path(__file__).parent
hf = json.loads((D / "hf_hits.json").read_text())
rows = [json.loads(line) for line in (D / "results.jsonl").read_text().splitlines()]


def sign(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def cmp(h: dict, r: dict) -> str:
    c = [q for q in h if q in r]
    if not c:
        return ""
    w = sum(h[q] and not r[q] for q in c)
    l = sum(r[q] and not h[q] for q in c)
    return f"+{w}/-{l} p={sign(w, l):.3f}"


res: dict = {}
for r in rows:
    res.setdefault((r["label"], r["condition"]), {})[r["id"]] = r

print(f"{'label':16} {'condition':10} {'accuracy':>15}  {'vs HF same':>16}  {'vs HF full':>17}  "
      f"errors  prefill s (median)  answer s (median)")
for (lab, cond), g in sorted(res.items()):
    h = {q: r["choice_hit"] for q, r in g.items()}
    a = sum(h.values())
    ok = [r for r in g.values() if not r.get("error")]
    ps = [r["prompt_ms"] / 1000 for r in ok]
    tot = [(r["prompt_ms"] + r["predicted_ms"]) / 1000 for r in ok]
    errors = sum(1 for r in g.values() if r.get("error"))
    print(f"{lab:16} {cond:10} {a:3d}/{len(h)} ({a / len(h):.3f})  {cmp(h, hf.get(cond, {})):>16}  "
          f"{cmp(h, hf['full']):>17}  {errors:6d}  {st.median(ps):18.2f}  {st.median(tot):17.2f}")
