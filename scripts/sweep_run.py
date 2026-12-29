#!/usr/bin/env python3
"""One size-sweep run for one (model, quantization, patient).

Modes:
  closed_book   question only, no context (guessing / parametric floor)
  full_context  whole patient record in the prompt (ceiling for this model + quantization)
  cartridge     teacher = the same fake-quantized model with the full record in context;
                cartridge trained against that same quantized base, then evaluated at each
                KV storage precision in --kv-eval. With --train-steps 0 the cartridge is the
                untrained KV of the record start, of a summary (--prefix-source summary), or of
                BM25-retrieved passages, one cartridge per question (--prefix-source retrieval)

Before any weights load, every prompt is tokenized with this model's tokenizer and the run
fails loudly (exit 2, status "does_not_fit" in result.json) if anything exceeds the context
window. Nothing is ever truncated.

Usage:
    python scripts/sweep_run.py --config configs/size_sweep.yaml \\
        --model Qwen/Qwen3-0.6B --quant int4 --mode cartridge --slots 512 \\
        --kv-eval bf16 int8 --patient 1
"""

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from cartridges.benchmarks.text_benchmark import (  # noqa: E402
    BOOTSTRAP_ANSWER_PROMPT,
    PREFIX_SUFFIXES,
    build_training_dataset,
    context_system_prompt,
)
from cartridges.core import (  # noqa: E402
    TrainableKVCartridge,
    initialize_from_kvzip_scores,
    initialize_from_prefix_text,
)
from cartridges.core.kvzip_scoring import KVzipScorer  # noqa: E402
from cartridges.sweep.budget import MB  # noqa: E402
from cartridges.sweep.config import (  # noqa: E402
    bootstrap_path,
    bootstrap_tag,
    load_config,
    run_dir,
    summary_path,
    supervision_path,
)
from cartridges.sweep.kv_quant import kv_bytes_per_slot, with_kv_precision  # noqa: E402
from cartridges.sweep.longhealth import (  # noqa: E402
    ANSWER_INSTRUCTION,
    EVAL_VERSION,
    eval_items,
    load_benchmark,
    mcq_training_records,
    patient_record,
    patient_text,
    score,
)
from cartridges.sweep.models import (  # noqa: E402
    PromptAdapter,
    attention_info,
    cache_visibility,
    clean_answer,
    greedy_generate,
    load_model,
)
from cartridges.sweep.retrieval import (  # noqa: E402
    BM25, join, query_logprob, rank_scores, select, split_passages, top_candidates)
from cartridges.train.cartridge import select_holdout, train_cartridge  # noqa: E402


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fail_fit(result_path: Path, base: dict, reason: str, needed: int, limit: int) -> int:
    payload = {**base, "status": "does_not_fit", "reason": reason,
               "tokens_needed": needed, "context_limit": limit}
    _write(result_path, payload)
    print(f"\nDOES NOT FIT: {reason}: needs {needed} tokens, context window is {limit}.",
          file=sys.stderr)
    return 2


def _eval(model, adapter, items, build_input, device, max_new_tokens):
    """build_input(item) -> (input_ids, cache). Returns per-question records."""
    records = []
    for item in items:
        input_ids, cache = build_input(item)
        t0 = time.perf_counter()
        ids = greedy_generate(model, input_ids.to(device), cache, adapter.stop_ids, max_new_tokens)
        answer = clean_answer(adapter.tokenizer.decode(ids, skip_special_tokens=True))
        hits = score(answer, item)
        records.append({"id": item["id"], "answer": answer, **hits,
                        "seconds": time.perf_counter() - t0})
        mark = "+" if hits["choice_hit"] else "-"
        print(f"  {mark} {item['id']}: chose {hits['choice']}  {answer[:100]!r}  "
              f"[expected {item['correct_letter']}) {item['correct_text'][:60]!r}]")
    return records


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def bootstrap_eval_set(examples: list[dict], n: int, holdout: int,
                       sampling: str = "first") -> list[dict]:
    """The held-out validation questions plus n training questions spread over the rest."""
    idx = set(select_holdout(len(examples), holdout, sampling)) if holdout else set()
    held = [{**ex, "split": "heldout"} for i, ex in enumerate(examples) if i in idx]
    rest = [ex for i, ex in enumerate(examples) if i not in idx]
    picks = sorted({round(i * (len(rest) - 1) / max(1, n - 1)) for i in range(min(n, len(rest)))})
    return held + [{**rest[i], "split": "train"} for i in picks]


def score_short_answer(answer: str, expected: str) -> dict:
    pred, gold = _norm(answer), _norm(expected)
    p, g = pred.split(), gold.split()
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    f1 = 0.0 if not common else 2 * common / (len(p) + len(g))
    return {"exact": pred == gold, "contains": bool(gold) and gold in pred, "f1": f1}


def _eval_bootstrap(model, adapter, examples, build_input, device, max_new_tokens) -> dict:
    """Short-answer accuracy on bootstrap questions, prompted exactly as in training."""
    records = []
    for ex in examples:
        user = f"{ex['question'].strip()}\n\n{BOOTSTRAP_ANSWER_PROMPT}"
        input_ids, cache = build_input(user)
        ids = greedy_generate(model, input_ids.to(device), cache, adapter.stop_ids, max_new_tokens)
        answer = clean_answer(adapter.tokenizer.decode(ids, skip_special_tokens=True))
        records.append({"question": ex["question"], "expected": ex["expected_answer"],
                        "split": ex["split"], "answer": answer,
                        **score_short_answer(answer, ex["expected_answer"])})
    summary = {}
    for split in ("train", "heldout"):
        rs = [r for r in records if r["split"] == split]
        if rs:
            summary[split] = {"n": len(rs), **{k: sum(r[k] for r in rs) / len(rs)
                                               for k in ("exact", "contains", "f1")}}
            print(f"  [bootstrap {split}] n={len(rs)} exact {summary[split]['exact']:.2f} "
                  f"contains {summary[split]['contains']:.2f} f1 {summary[split]['f1']:.2f}")
    return {"summary": summary, "records": records}


def _row(base: dict, kv: str, records: list[dict], weight_bytes: int, kv_bytes: float,
         budget_mb: float) -> dict:
    n = len(records)
    correct = sum(r["choice_hit"] for r in records)
    substring = sum(r["substring_hit"] for r in records)
    no_choice = sum(r["choice"] is None for r in records)
    total = weight_bytes + kv_bytes
    return {
        **base,
        "kv_precision": kv,
        "n_questions": n,
        "correct": correct,
        "correct_substring": substring,
        "no_choice": no_choice,
        "accuracy": correct / n,
        "substring_accuracy": substring / n,
        "weight_mb": weight_bytes / MB,
        "cartridge_mb": kv_bytes / MB,
        "total_mb": total / MB,
        "over_budget": total > budget_mb * MB,
        "questions": records,
    }


def _train_config(cfg: dict) -> dict:
    """Everything that changes a trained cartridge; a stored result with another value reruns."""
    tag = bootstrap_tag(cfg)
    train = {**cfg["train"], **({"bootstrap": tag} if tag else {})}
    if cfg["teacher"] != "self":
        train["teacher"] = cfg["teacher"]
    if train.get("target_format") == "qa":  # the default; results from before the key match
        del train["target_format"]
    if train.get("eval_checkpoint") == "best":  # likewise
        del train["eval_checkpoint"]
    if train.get("holdout_sampling") == "first":  # likewise
        del train["holdout_sampling"]
    if not train.get("anchor_weight"):  # likewise
        train.pop("anchor_weight", None)
    if train.get("prefix_suffix", "none") == "none":  # likewise
        train.pop("prefix_suffix", None)
    if train.get("prefix_source", "record") == "record":  # likewise
        train.pop("prefix_source", None)
        train.pop("summarizer", None)
    if train.get("prefix_source") != "retrieval":
        train.pop("passage_tokens", None)
    if train.get("retrieval_query", "options") == "options":  # the default; older results match
        train.pop("retrieval_query", None)
    if train.get("retrieval_rerank", "none") == "none":  # likewise
        train.pop("retrieval_rerank", None)
        train.pop("rerank_candidates", None)
    if train.get("init", "prefix") == "prefix":  # likewise
        train.pop("init", None)
        train.pop("kvzip_prefix_tokens", None)
    else:
        train.setdefault("kvzip_prefix_tokens", 256)
    return train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/size_sweep.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--quant", choices=["bf16", "int8", "int4"], required=True)
    parser.add_argument("--mode", choices=["closed_book", "full_context", "cartridge"], required=True)
    parser.add_argument("--slots", type=int, default=None)
    parser.add_argument("--slot-tag", default=None,
                        help="Run label for cartridge runs (default s<slots>; e.g. max_bf16kv).")
    parser.add_argument("--kv-eval", nargs="+", default=["bf16"], choices=["bf16", "int8"])
    parser.add_argument("--patient", type=int, required=True)
    parser.add_argument("--quant-group-size", type=int, default=None,
                        help="Override quant_group_size (quantized runs go to <quant>_g<N>/).")
    parser.add_argument("--train-steps", type=int, default=None,
                        help="Override train.steps. 0 = untrained: the cartridge is the prefix "
                             "KV itself, no teacher pass and no optimizer step (1 = the older "
                             "one-step _init baseline).")
    parser.add_argument("--lr", type=float, default=None, help="Override train.learning_rate.")
    parser.add_argument("--target-format", choices=["qa", "mcq"], default=None,
                        help="Override train.target_format: qa = short answer, mcq = bootstrap "
                             "questions as five-option items in the eval format.")
    parser.add_argument("--teacher", default=None,
                        help="Override teacher: 'self' (the same quantized model) or a model id "
                             "with the same tokenizer, loaded in bf16 (e.g. Qwen/Qwen3-8B).")
    parser.add_argument("--eval-checkpoint", choices=["best", "final"], default=None,
                        help="Override train.eval_checkpoint: best = lowest held-out val loss "
                             "(default), final = the cartridge after the last step.")
    parser.add_argument("--holdout-sampling", choices=["first", "spread"], default=None,
                        help="Override train.holdout_sampling: which 16 bootstrap questions are "
                             "held out for validation (first = the old default, from the record "
                             "start; spread = evenly over the set).")
    parser.add_argument("--anchor-weight", type=float, default=None,
                        help="Override train.anchor_weight: penalty on the cartridge's relative "
                             "squared distance from its untrained (prefix) values.")
    parser.add_argument("--init", choices=["prefix", "kvzip"], default=None,
                        help="Override train.init for untrained (0-step) cartridges: prefix = the "
                             "first N record tokens; kvzip = the first --kvzip-prefix-tokens plus "
                             "the KVzip+-highest-scoring tokens from the rest of the record.")
    parser.add_argument("--kvzip-prefix-tokens", type=int, default=None,
                        help="Override train.kvzip_prefix_tokens (default 256).")
    parser.add_argument("--prefix-suffix", choices=sorted(PREFIX_SUFFIXES), default=None,
                        help="Override train.prefix_suffix for untrained prefix cartridges: end "
                             "the cut-off record with a note that the rest is omitted, inside the "
                             "same slot count (none = the plain cut).")
    parser.add_argument("--prefix-source", choices=["record", "summary", "retrieval"], default=None,
                        help="Override train.prefix_source for untrained prefix cartridges: record "
                             "= the record itself (cut at --slots); summary = a summary sized to "
                             "--slots by scripts/sweep_summarize.py (fewer slots if it is shorter); "
                             "retrieval = per question, the BM25-best record passages that fit "
                             "in --slots, in record order.")
    parser.add_argument("--passage-tokens", type=int, default=128,
                        help="Passage size for --prefix-source retrieval.")
    parser.add_argument("--retrieval-query", choices=["options", "question"], default="options",
                        help="BM25 query for --prefix-source retrieval: options = the question "
                             "plus its five options; question = the question alone.")
    parser.add_argument("--retrieval-rerank", choices=["none", "model"], default="none",
                        help="Reorder BM25's top --rerank-candidates passages before packing: "
                             "model = by the log-probability the (quantized) model gives the "
                             "query after each passage.")
    parser.add_argument("--rerank-candidates", type=int, default=20,
                        help="How many BM25-best passages --retrieval-rerank model rescores.")
    parser.add_argument("--summarizer", default="Qwen/Qwen3-8B",
                        help="Model that wrote the summary for --prefix-source summary.")
    parser.add_argument("--eval-bootstrap", type=int, default=0, metavar="N",
                        help="Also score short answers on the held-out validation questions plus "
                             "N training bootstrap questions (cartridge: bf16 KV only).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "cartridge" and not args.slots:
        parser.error("--slots is required for --mode cartridge")

    cfg = load_config(args.config)
    if args.quant_group_size:
        cfg["quant_group_size"] = args.quant_group_size
    if args.train_steps is not None:
        cfg["train"]["steps"] = args.train_steps
    if args.lr:
        cfg["train"]["learning_rate"] = args.lr
    if args.target_format:
        cfg["train"]["target_format"] = args.target_format
    if args.teacher:
        cfg["teacher"] = args.teacher
    if args.eval_checkpoint:
        cfg["train"]["eval_checkpoint"] = args.eval_checkpoint
    if args.holdout_sampling:
        cfg["train"]["holdout_sampling"] = args.holdout_sampling
    if args.anchor_weight is not None:
        cfg["train"]["anchor_weight"] = args.anchor_weight
    if args.init:
        cfg["train"]["init"] = args.init
    if args.kvzip_prefix_tokens is not None:
        cfg["train"]["kvzip_prefix_tokens"] = args.kvzip_prefix_tokens
    if args.prefix_suffix:
        cfg["train"]["prefix_suffix"] = args.prefix_suffix
    if args.prefix_source:
        cfg["train"]["prefix_source"] = args.prefix_source
    source = cfg["train"].get("prefix_source", "record")
    if source != "record":
        if cfg["train"]["steps"] != 0 or cfg["train"].get("init", "prefix") != "prefix" \
                or cfg["train"].get("prefix_suffix", "none") != "none":
            parser.error(f"--prefix-source {source} is only supported for untrained prefix "
                         "cartridges without --prefix-suffix")
        if source == "summary":
            cfg["train"]["summarizer"] = args.summarizer
        else:
            cfg["train"]["passage_tokens"] = args.passage_tokens
            cfg["train"]["retrieval_query"] = args.retrieval_query
            cfg["train"]["retrieval_rerank"] = args.retrieval_rerank
            cfg["train"]["rerank_candidates"] = args.rerank_candidates
    if args.retrieval_rerank != "none" and source != "retrieval":
        parser.error("--retrieval-rerank needs --prefix-source retrieval")
    if cfg["train"].get("init", "prefix") == "kvzip" and cfg["train"]["steps"] != 0:
        parser.error("--init kvzip is only supported for untrained cartridges (--train-steps 0)")
    if cfg["train"].get("prefix_suffix", "none") != "none" and (
            cfg["train"]["steps"] != 0 or cfg["train"].get("init", "prefix") != "prefix"):
        parser.error("--prefix-suffix is only supported for untrained prefix cartridges")
    # Group size is always in the directory name, so changing the default never mixes sizes.
    quant_dir = args.quant if args.quant == "bf16" else f"{args.quant}_g{cfg['quant_group_size']}"
    tag = args.slot_tag or (args.mode if args.mode != "cartridge" else f"s{args.slots}")
    out = run_dir(cfg, args.model, quant_dir, tag, args.patient)
    result_path = out / "result.json"
    if result_path.exists() and not args.force:
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        status = previous.get("status")
        same_train = args.mode != "cartridge" or status != "ok" \
            or previous["rows"][0].get("train_config") == _train_config(cfg)
        has_boot = not args.eval_bootstrap or status != "ok" or "bootstrap_eval" in previous
        if status in ("ok", "does_not_fit") and previous.get("eval_version") == EVAL_VERSION \
                and same_train and has_boot:
            print(f"Already done ({status}): {result_path}")
            return 0
        print(f"Re-running stale result (status={status}, eval_version="
              f"{previous.get('eval_version')}, current {EVAL_VERSION}, same train config "
              f"{same_train}): {result_path}")
    out.mkdir(parents=True, exist_ok=True)

    slice_id = f"lh_p{args.patient:02d}"
    record = patient_record(load_benchmark(cfg["benchmark_json"]), args.patient)
    text = patient_text(record)
    items = eval_items(record, args.patient, cfg["questions_per_patient"])
    system_prompt = context_system_prompt(text)
    # Text the untrained prefix cartridge is built from: the record itself, or its summary.
    init_prompt, summary = system_prompt, None
    from_summary = args.mode == "cartridge" \
        and cfg["train"].get("prefix_source", "record") == "summary"
    from_retrieval = args.mode == "cartridge" \
        and cfg["train"].get("prefix_source", "record") == "retrieval"
    if from_summary:
        sfile = summary_path(cfg, args.summarizer, args.model, args.patient, args.slots)
        if not sfile.exists():
            raise SystemExit(f"Missing {sfile}. Run scripts/sweep_summarize.py first.")
        summary = json.loads(sfile.read_text(encoding="utf-8"))
        init_prompt = context_system_prompt(summary["summary"])
    info = attention_info(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    adapter = PromptAdapter(tokenizer, args.model)
    max_new = cfg["eval"]["max_new_tokens"]
    limit = info["max_position_embeddings"]
    budget_mb = cfg["budget_mb"]

    base = {
        "eval_version": EVAL_VERSION,
        "model": args.model, "quant": args.quant, "group_size": cfg["quant_group_size"],
        "mode": args.mode, "tag": tag, "slots": args.slots, "patient": args.patient,
        "teacher": cfg["teacher"], "budget_mb": budget_mb, "attention": info,
        "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
    }

    # ── Fit checks: tokenize everything with this model's tokenizer, never truncate ──────
    sys_msg = {"role": "system", "content": system_prompt}
    query_lens = [adapter.query_ids(None, it["prompt"]).shape[-1] for it in items]
    full_prompts = None
    if args.mode in ("full_context", "cartridge"):
        full_prompts = [adapter.chat_ids([sys_msg, {"role": "user", "content": it["prompt"]}])
                        for it in items]
        need = max(len(p) for p in full_prompts) + max_new
        if need > limit:
            return _fail_fit(result_path, base, "full record + longest eval question", need, limit)

    answer_records = None
    retrieved = None  # per-question retrieval cartridges (--prefix-source retrieval only)
    if args.mode == "cartridge":
        if cfg["train"]["steps"] > 0:  # bootstrap + teacher fit only matter when training
            boot_file = bootstrap_path(cfg, args.patient)
            if not boot_file.exists():
                raise SystemExit(f"Missing {boot_file}. Run scripts/sweep_bootstrap.py first.")
            boot = json.loads(boot_file.read_text(encoding="utf-8"))
            if cfg["train"].get("target_format", "qa") == "mcq":
                answer_records = mcq_training_records(boot["examples"], seed=cfg["train"]["seed"])
            else:
                answer_records = [
                    {"question": ex["question"].strip(),
                     "user_message": f"{ex['question'].strip()}\n\n{BOOTSTRAP_ANSWER_PROMPT}",
                     "assistant_text": ex["expected_answer"].strip(),
                     "expected_answer": ex["expected_answer"].strip()}
                    for ex in boot["examples"]
                ]
            longest_user = max(answer_records, key=lambda r: len(r["user_message"]))["user_message"]
            longest_target = max(
                len(tokenizer.encode(r["assistant_text"], add_special_tokens=False)) + 1
                for r in answer_records
            )
            need = len(adapter.chat_ids([sys_msg, {"role": "user", "content": longest_user}])) \
                + longest_target
            if cfg["teacher"] != "self":
                limit_teacher = attention_info(cfg["teacher"])["max_position_embeddings"]
                if AutoTokenizer.from_pretrained(cfg["teacher"]).get_vocab() != tokenizer.get_vocab():
                    raise SystemExit(f"Teacher {cfg['teacher']} tokenizer differs from {args.model}.")
            else:
                limit_teacher = limit
            if need > min(limit, limit_teacher):
                return _fail_fit(result_path, base, "teacher prompt (full record + bootstrap question)",
                                 need, min(limit, limit_teacher))
        doc_tokens = adapter.num_text_tokens(adapter.init_text(init_prompt))
        base["doc_tokens"] = doc_tokens
        if from_summary:
            # The cartridge is the whole summary prompt; a short summary uses fewer slots.
            base["slots_target"] = args.slots
            base["summary"] = {k: summary[k] for k in
                               ("summarizer", "cart_tokens", "summary_tokens", "cut", "record_tokens")}
            if doc_tokens > args.slots:
                raise SystemExit(f"Summary prompt is {doc_tokens} tokens, over {args.slots} slots.")
            args.slots = base["slots"] = doc_tokens
        retrieved = None
        if from_retrieval:
            # One cartridge per question, at most --slots long. Memory is charged at --slots.
            def cart_tokens(t: str) -> int:
                return adapter.num_text_tokens(adapter.init_text(context_system_prompt(t)))
            passages = split_passages(text, adapter.num_text_tokens, args.passage_tokens)
            bm25 = BM25(passages)
            queries = {it["id"]: it["question"] if args.retrieval_query == "question"
                       else it["prompt"].removesuffix(ANSWER_INSTRUCTION) for it in items}
            bm25_scores = {i: bm25.scores(q) for i, q in queries.items()}

            def build_retrieved(scores_of: dict) -> dict:
                out = {}
                for it in items:
                    idx = select(passages, scores_of[it["id"]],
                                 lambda t: cart_tokens(t) <= args.slots)
                    if not idx:
                        raise SystemExit(f"{it['id']}: no passage fits in {args.slots} slots.")
                    body = join(passages, idx)
                    out[it["id"]] = {"passages": idx, "tokens": cart_tokens(body),
                                     "answer_in_context": it["correct_text"] in body.lower(),
                                     "prompt": context_system_prompt(body)}
                return out

            def record_retrieval(found: dict) -> None:
                used = [r["tokens"] for r in found.values()]
                base["retrieval"] = {"num_passages": len(passages),
                                     "passage_tokens": args.passage_tokens,
                                     "query": args.retrieval_query,
                                     "rerank": args.retrieval_rerank,
                                     "slots_mean": sum(used) / len(used), "slots_min": min(used),
                                     "answer_in_context": sum(r["answer_in_context"]
                                                              for r in found.values())}
                print(f"[retrieval {args.retrieval_rerank}] {len(passages)} passages; cartridges "
                      f"{min(used)}-{max(used)} slots (mean {base['retrieval']['slots_mean']:.0f});"
                      f" answer text in context for {base['retrieval']['answer_in_context']}/"
                      f"{len(items)} questions")

            retrieved = build_retrieved(bm25_scores)
            record_retrieval(retrieved)
        if args.slots > doc_tokens:
            return _fail_fit(result_path, base,
                             f"{args.slots} slots exceed the {doc_tokens}-token record used for "
                             "prefix initialization", args.slots, doc_tokens)
        need = args.slots + max(query_lens) + max_new
        if need > limit:
            return _fail_fit(result_path, base, "cartridge slots + longest query", need, limit)
    else:
        need = max(query_lens) + max_new
        if need > limit:
            return _fail_fit(result_path, base, "longest eval question", need, limit)

    boot_set = None
    if args.eval_bootstrap:
        boot_file = bootstrap_path(cfg, args.patient)
        if not boot_file.exists():
            raise SystemExit(f"Missing {boot_file}. Run scripts/sweep_bootstrap.py first.")
        # train_cartridge holds out its first 16 examples (validation_examples default).
        holdout = 16 if cfg["train"].get("holdout_validation") else 0
        boot_set = bootstrap_eval_set(
            json.loads(boot_file.read_text(encoding="utf-8"))["examples"],
            args.eval_bootstrap, holdout, cfg["train"].get("holdout_sampling", "first"))
    boot_result = None

    # ── Load the (fake-quantized) model used as teacher, student base, and evaluator ─────
    t_load = time.perf_counter()
    model, tokenizer, quant_report = load_model(
        args.model, args.quant, cfg["quant_group_size"], args.device
    )
    base["quant_report"] = quant_report
    base["load_seconds"] = time.perf_counter() - t_load
    weight_bytes = quant_report["weight_bytes"]
    print(f"[{args.model} {args.quant}] analytic weights {weight_bytes / MB:.1f} MB, "
          f"rel. weight error {quant_report['weighted_rel_error']:.4f}")
    shape = (info["num_hidden_layers"], info["num_key_value_heads"], info["head_dim"])

    if retrieved is not None and args.retrieval_rerank == "model":
        # Rescore BM25's best candidates with the quantized model itself, then pack as before.
        t_rr = time.perf_counter()
        model.eval()
        rr_scores, rr_tokens = {}, []
        for i, q in queries.items():
            cands = top_candidates(bm25_scores[i], args.rerank_candidates)
            lp = {c: query_logprob(model, tokenizer, passages[c], q, args.device) for c in cands}
            rr_scores[i] = rank_scores(len(passages), sorted(cands, key=lambda c: (-lp[c], c)))
            rr_tokens.append(sum(adapter.num_text_tokens(passages[c] + "\n\n" + q) for c in cands))
        bm25_retrieved = retrieved
        retrieved = build_retrieved(rr_scores)
        record_retrieval(retrieved)
        base["retrieval"].update(
            rerank_candidates=args.rerank_candidates,
            rerank_seconds=time.perf_counter() - t_rr,
            rerank_tokens_mean=sum(rr_tokens) / len(rr_tokens),
            bm25_answer_in_context=sum(r["answer_in_context"] for r in bm25_retrieved.values()),
            same_passages_as_bm25=sum(retrieved[i]["passages"] == bm25_retrieved[i]["passages"]
                                      for i in retrieved))

    rows = []
    if args.mode == "closed_book":
        records = _eval(model, adapter, items,
                        lambda it: (adapter.query_ids(None, it["prompt"]), None),
                        args.device, max_new)
        rows.append(_row(base, "none", records, weight_bytes, 0, budget_mb))
        if boot_set:
            print("\n── bootstrap questions, closed book ──")
            boot_result = _eval_bootstrap(model, adapter, boot_set,
                                          lambda u: (adapter.query_ids(None, u), None),
                                          args.device, max_new)

    elif args.mode == "full_context":
        prompts = {it["id"]: p for it, p in zip(items, full_prompts, strict=True)}
        records = _eval(model, adapter, items,
                        lambda it: (torch.tensor([prompts[it["id"]]]), None),
                        args.device, max_new)
        mean_tokens = sum(len(p) for p in full_prompts) / len(full_prompts)
        kv = mean_tokens * kv_bytes_per_slot(*shape, "bf16")
        base["full_context_tokens_mean"] = mean_tokens
        rows.append(_row(base, "bf16", records, weight_bytes, kv, budget_mb))
        if boot_set:
            print("\n── bootstrap questions, full record in context ──")
            boot_result = _eval_bootstrap(
                model, adapter, boot_set,
                lambda u: (torch.tensor([adapter.chat_ids(
                    [sys_msg, {"role": "user", "content": u}])]), None),
                args.device, max_new)

    elif cfg["train"]["steps"] == 0:
        # Untrained: no teacher pass, no optimizer step. prefix = the KV of the first `slots`
        # record tokens; kvzip = KVzip+-selected tokens from the whole record, re-read in order.
        init = cfg["train"].get("init", "prefix")
        t_init = time.perf_counter()
        if init == "kvzip":
            # KVzip+ needs attention weights, which only eager attention returns.
            model.set_attn_implementation("eager")
            scorer = KVzipScorer(model=model, tokenizer=tokenizer, chunk_size=1024)
            cart = initialize_from_kvzip_scores(
                scorer=scorer, model=model, tokenizer=tokenizer,
                text=adapter.init_text(system_prompt), num_tokens=args.slots,
                num_frozen_tokens=cfg["train"]["num_frozen_tokens"],
                prefix_tokens=cfg["train"].get("kvzip_prefix_tokens", 256),
            ).to(args.device)
            model.set_attn_implementation("sdpa")
        elif from_retrieval:
            carts = {i: initialize_from_prefix_text(
                         model=model, tokenizer=tokenizer, text=adapter.init_text(r["prompt"]),
                         num_tokens=r["tokens"], num_frozen_tokens=cfg["train"]["num_frozen_tokens"],
                     ).to(args.device) for i, r in retrieved.items()}
            cart = max(carts.values(), key=lambda c: c.num_tokens)
        else:
            suffix = PREFIX_SUFFIXES[cfg["train"].get("prefix_suffix", "none")]
            cart = initialize_from_prefix_text(
                model=model, tokenizer=tokenizer, text=adapter.init_text(init_prompt),
                num_tokens=args.slots, num_frozen_tokens=cfg["train"]["num_frozen_tokens"],
                suffix_text=suffix,
            ).to(args.device)
        base["train"] = {"steps": 0, "untrained": True, "init": init,
                         "prefix_suffix": cfg["train"].get("prefix_suffix", "none"),
                         "prefix_source": cfg["train"].get("prefix_source", "record"),
                         "init_seconds": time.perf_counter() - t_init}
        base["train_config"] = _train_config(cfg)

    if args.mode == "cartridge" and cfg["train"]["steps"] > 0:
        sup = supervision_path(cfg, args.model, args.quant, args.patient)
        if not sup.exists():
            sup.parent.mkdir(parents=True, exist_ok=True)
            tmp = sup.with_name(f"{sup.name}.tmp{os.getpid()}")
            t0 = time.perf_counter()
            teacher = model
            if cfg["teacher"] != "self":
                # Separate full-precision teacher; only the student counts toward the budget.
                teacher, _, _ = load_model(cfg["teacher"], "bf16", cfg["quant_group_size"],
                                           args.device)
                print(f"[teacher] {cfg['teacher']} bf16 with the full record in context")
            build_training_dataset(
                corpus_text=text, slice_id=slice_id, answer_records=answer_records,
                output_path=tmp, device=args.device, top_logprobs=cfg["train"]["top_logprobs"],
                model=teacher, tokenizer=tokenizer, eos_token_id=adapter.turn_end_id,
                chat_prompt_ids=adapter.chat_ids,
            )
            if teacher is not model:
                del teacher
                torch.cuda.empty_cache()
            os.replace(tmp, sup)
            base["supervision_seconds"] = time.perf_counter() - t0
        base["supervision_path"] = str(sup)

        tr = cfg["train"]
        summary = train_cartridge(
            dataset_path=sup, output_dir=out / "train", slice_id=slice_id, device=args.device,
            cartridge_tokens=args.slots, num_frozen_tokens=tr["num_frozen_tokens"],
            learning_rate=tr["learning_rate"], steps=tr["steps"], seed=tr["seed"],
            validation_interval=tr["validation_interval"],
            holdout_validation=tr.get("holdout_validation", False),
            holdout_sampling=tr.get("holdout_sampling", "first"),
            anchor_weight=float(tr.get("anchor_weight", 0.0)),
            initialization_text=adapter.init_text(system_prompt),
            model=model, tokenizer=tokenizer, prompt_fn=adapter.query_ids,
        )
        use_final = tr.get("eval_checkpoint", "best") == "final"
        eval_key = "final_cartridge_path" if use_final else "cartridge_path"
        if not tr["keep_checkpoints"]:
            for key in ("cartridge_path", "final_cartridge_path", "checkpoint_path"):
                if key != eval_key:
                    Path(summary[key]).unlink(missing_ok=True)
        base["train"] = {k: summary[k] for k in (
            "best_loss", "best_step", "initial_loss", "final_loss", "train_loop_seconds",
            "validation_history")}
        base["train"]["cartridge_path"] = summary[eval_key]
        base["train"]["eval_step"] = tr["steps"] if use_final else summary["best_step"]
        base["train_config"] = _train_config(cfg)
        t = base["train"]
        val = t["validation_history"]
        print(f"[train] val loss {val[0]['validation_loss']:.4f} (step {val[0]['step']}) -> best "
              f"{t['best_loss']:.4f} (step {t['best_step']}/{tr['steps']}), "
              f"{t['train_loop_seconds']:.0f} s")

        cart = TrainableKVCartridge.load(base["train"]["cartridge_path"], device=args.device)

    if args.mode == "cartridge":
        if from_retrieval:
            bad = [i for i, c in carts.items() if c.num_tokens != retrieved[i]["tokens"]]
            if bad:
                raise RuntimeError(f"Retrieval cartridges with the wrong slot count: {bad}")
        elif cart.num_tokens != args.slots:
            raise RuntimeError(f"Cartridge holds {cart.num_tokens} slots, {args.slots} requested.")
        base["cache_visibility"] = cache_visibility(model, cart)
        vis = base["cache_visibility"]
        if vis["layers_seeing_all_slots"] < info["num_hidden_layers"]:
            print(f"WARNING: only {vis['layers_seeing_all_slots']}/{info['num_hidden_layers']} "
                  f"layers keep all {cart.num_tokens} slots (min kept: {vis['min_stored_slots']}).")

        for kv in args.kv_eval:
            print(f"\n── eval: {args.slots} slots, KV {kv} ──")
            if from_retrieval:
                per_q = {i: with_kv_precision(c, kv) for i, c in carts.items()}
                records = _eval(model, adapter, items,
                                lambda it, s=per_q: (adapter.query_ids(None, it["prompt"]),
                                                     s[it["id"]].as_cache(model.config)),
                                args.device, max_new)
                for r in records:
                    q = retrieved[r["id"]]
                    r.update(slots=q["tokens"], passages=q["passages"],
                             answer_in_context=q["answer_in_context"])
            else:
                stored = with_kv_precision(cart, kv)
                records = _eval(model, adapter, items,
                                lambda it, c=stored: (adapter.query_ids(None, it["prompt"]),
                                                      c.as_cache(model.config)),
                                args.device, max_new)
            kv_bytes = args.slots * kv_bytes_per_slot(*shape, kv)
            rows.append(_row(base, kv, records, weight_bytes, kv_bytes, budget_mb))
        if boot_set:
            print(f"\n── bootstrap questions, {args.slots} slots, KV bf16 ──")
            stored = with_kv_precision(cart, "bf16")
            boot_result = _eval_bootstrap(
                model, adapter, boot_set,
                lambda u: (adapter.query_ids(None, u), stored.as_cache(model.config)),
                args.device, max_new)

    payload = {"status": "ok", "eval_version": EVAL_VERSION, "rows": rows}
    if boot_result is not None:
        payload["bootstrap_eval"] = boot_result
    _write(result_path, payload)
    for r in rows:
        print(f"\n[{tag} KV={r['kv_precision']}] {r['correct']}/{r['n_questions']} "
              f"(no option chosen: {r['no_choice']}, substring {r['correct_substring']})  "
              f"total {r['total_mb']:.1f} MB{'  OVER BUDGET' if r['over_budget'] else ''}")
    print(f"Saved {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
