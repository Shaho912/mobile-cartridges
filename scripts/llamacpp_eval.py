#!/usr/bin/env python3
"""LongHealth on a real quantized GGUF through llama-server, with the sweep's exact prompts.

Each condition is built as token ids with the same tokenizer and code as scripts/sweep_run.py
and sent raw to llama-server's /completion, so only the runtime and the quantization differ:

  closed      the question alone
  prefix      first --slots tokens of the context prompt (the untrained record-start cartridge)
  retrieval   the BM25-best passages that fit in --slots, in record order (one per question)
  full        the whole record in the system prompt

llama-server keeps the KV of the previous prompt (cache_prompt), so the prefix condition reuses
its cartridge across a patient's questions, as a deployed cartridge would. Timings come from the
server: prompt_n is the number of tokens actually prefilled for that question.

Usage:
    llama-server -m Qwen3-0.6B-Q4_0.gguf -c 1024 -fa on -ctk q8_0 -ctv q8_0 -np 1 --port 8090
    python scripts/llamacpp_eval.py --benchmark longhealth_benchmark_v5.json \\
        --label q4_0 --conditions closed prefix retrieval --out results.jsonl
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from cartridges.benchmarks.text_benchmark import context_system_prompt  # noqa: E402
from cartridges.core.cartridge import prefix_token_ids  # noqa: E402
from cartridges.sweep.longhealth import (  # noqa: E402
    ANSWER_INSTRUCTION,
    eval_items,
    load_benchmark,
    patient_record,
    patient_text,
    score,
)
from cartridges.sweep.models import PromptAdapter, clean_answer  # noqa: E402
from cartridges.sweep.retrieval import BM25, join, select, split_passages  # noqa: E402

P19 = [1, 2, 3, 4, 6] + list(range(7, 21))


def complete(url: str, ids: list[int], max_new: int, cache: bool = True) -> dict:
    body = json.dumps({"prompt": ids, "n_predict": max_new, "temperature": 0, "top_k": 1,
                       "cache_prompt": cache}).encode()
    req = urllib.request.Request(f"{url}/completion", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HF id for the tokenizer.")
    ap.add_argument("--label", required=True, help="Run label, e.g. the GGUF quant type.")
    ap.add_argument("--conditions", nargs="+", default=["closed", "prefix", "retrieval"],
                    choices=["closed", "prefix", "retrieval", "full"])
    ap.add_argument("--patients", nargs="+", type=int, default=P19)
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--passage-tokens", type=int, default=128)
    ap.add_argument("--questions", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--no-cache", action="store_true",
                    help="Prefill every prompt from scratch (no KV reuse between questions).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ad = PromptAdapter(tok, args.model)
    bench = load_benchmark(args.benchmark)
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["label"], r["condition"], r["slots"], r["id"]))

    def cart_tokens(t: str) -> int:
        return ad.num_text_tokens(ad.init_text(context_system_prompt(t)))

    with out.open("a", encoding="utf-8") as f:
        for cond in args.conditions:
            slots = args.slots if cond in ("prefix", "retrieval") else 0
            for p in args.patients:
                rec = patient_record(bench, p)
                text = patient_text(rec)
                items = eval_items(rec, p, args.questions)
                system = context_system_prompt(text)
                passages = bm25 = None
                if cond == "retrieval":
                    passages = split_passages(text, ad.num_text_tokens, args.passage_tokens)
                    bm25 = BM25(passages)
                for it in items:
                    if (args.label, cond, slots, it["id"]) in done:
                        continue
                    query = ad.query_ids(None, it["prompt"])[0].tolist()
                    if cond == "closed":
                        ids = query
                    elif cond == "full":
                        ids = ad.chat_ids([{"role": "system", "content": system},
                                           {"role": "user", "content": it["prompt"]}])
                    elif cond == "prefix":
                        ids = prefix_token_ids(tok, ad.init_text(system), slots)[0].tolist() + query
                    else:
                        q = it["prompt"].removesuffix(ANSWER_INSTRUCTION)
                        idx = select(passages, bm25.scores(q), lambda t: cart_tokens(t) <= slots)
                        cart = tok.encode(ad.init_text(context_system_prompt(join(passages, idx))),
                                          add_special_tokens=False)
                        ids = cart + query
                    t0 = time.perf_counter()
                    error = None
                    try:
                        r = complete(args.server, ids, args.max_new_tokens, not args.no_cache)
                    except urllib.error.HTTPError as e:
                        # A prompt longer than the server context is a miss, never truncated.
                        msg = e.read().decode(errors="replace")
                        if e.code != 400 or "context" not in msg:
                            raise
                        r, error = {"content": ""}, "exceeds_context"
                    answer = clean_answer(r["content"])
                    hits = score(answer, it)
                    tm = r.get("timings", {})
                    row = {"label": args.label, "condition": cond, "slots": slots, "id": it["id"],
                           "patient": p, "choice_hit": bool(hits["choice_hit"]),
                           "choice": hits["choice"], "answer": answer, "prompt_tokens": len(ids),
                           "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                           "predicted_n": tm.get("predicted_n"),
                           "predicted_ms": tm.get("predicted_ms"),
                           "wall_s": time.perf_counter() - t0, "error": error}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"{args.label} {cond:9} {it['id']} {'+' if row['choice_hit'] else '-'} "
                          f"{error or ''} prefill {row['prompt_n']} tok {row['prompt_ms'] or 0:.0f} ms, "
                          f"decode {row['predicted_n']} tok {row['predicted_ms'] or 0:.0f} ms",
                          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
