#!/usr/bin/env python3
"""Write a fact-dense summary of each patient record that fits a cartridge of N slots.

A served model (default Qwen/Qwen3-8B) summarizes the whole record without seeing any eval
question. The summary is sized in the STUDENT's tokens: the cartridge built from it is
``context_system_prompt(summary)`` (instructions + summary + closing), and that whole prompt
must fit in N slots. Too long: ask again for fewer words. Still too long after the retries:
cut at the last line break that fits. Much too short: ask again for more words.

Usage (vLLM server running with the summarizer):
    python scripts/sweep_summarize.py --base-url http://127.0.0.1:8000/v1 \\
        --model Qwen/Qwen3-0.6B --slots 512 1024 1435 2826
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openai import OpenAI  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from cartridges.benchmarks.text_benchmark import context_system_prompt  # noqa: E402
from cartridges.sweep.config import load_config, summary_path  # noqa: E402
from cartridges.sweep.longhealth import load_benchmark, patient_record, patient_text  # noqa: E402
from cartridges.sweep.models import PromptAdapter  # noqa: E402

PROMPT = """Below is the full medical record of one patient. Compress it into a reference sheet \
that will REPLACE the record: a reader will later answer detailed multiple-choice questions \
about this patient using only your sheet.

Keep as many specific facts as possible, exactly as written in the record: diagnoses with \
dates, staging and histology, procedures and surgeries with dates, medications and therapy \
regimens with doses and cycles, lab values with units and dates, imaging findings with sizes \
and locations, complications, and the order of events. Prefer exact numbers, dates and names \
over general statements. Use terse note style, one fact group per line, no prose and no \
commentary.

Use at most {words} words. Output only the sheet.

<record>
{record}
</record>"""

WORDS_PER_TOKEN = 0.55  # first guess for dense clinical notes; corrected per attempt
MIN_FILL = 0.85         # shorter than this fraction of the room: ask for more words


def summarize(client, model, record, words, max_tokens):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(words=words, record=record)}],
        max_completion_tokens=max_tokens,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return (response.choices[0].message.content or "").strip()


def cut_to_fit(text, fits):
    """Longest prefix of ``text`` that fits, ending at a line break, or else at a word.

    Line breaks first, so the sheet ends on a whole line; if that keeps under 80% of what a
    word cut keeps (e.g. one long paragraph), cut at the last word that fits instead."""
    lines = text.splitlines()
    while lines and not fits("\n".join(lines)):
        lines.pop()
    by_line = "\n".join(lines)
    words = text.split(" ")
    lo, hi = 0, len(words)  # largest k with words[:k] fitting
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(" ".join(words[:mid])):
            lo = mid
        else:
            hi = mid - 1
    by_word = " ".join(words[:lo])
    return by_line if len(by_line) >= 0.8 * len(by_word) else by_word


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/size_sweep.yaml")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="cartridges-local")
    parser.add_argument("--summarizer", default="Qwen/Qwen3-8B", help="Model the server runs.")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B",
                        help="Student model whose tokenizer sizes the cartridge.")
    parser.add_argument("--slots", type=int, nargs="+", required=True)
    parser.add_argument("--patients", type=int, nargs="+", default=None)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench = load_benchmark(cfg["benchmark_json"])
    adapter = PromptAdapter(AutoTokenizer.from_pretrained(args.model), args.model)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600)
    served = client.models.list().data[0].id
    if served.lower() != args.summarizer.lower():
        raise SystemExit(f"Server runs {served}, expected --summarizer {args.summarizer}.")

    def cart_tokens(summary: str) -> int:
        return adapter.num_text_tokens(adapter.init_text(context_system_prompt(summary)))

    overhead = cart_tokens("")
    for p in args.patients or cfg["patients"]:
        record = patient_text(patient_record(bench, p))
        for slots in args.slots:
            out = summary_path(cfg, args.summarizer, args.model, p, slots)
            if out.exists() and not args.force:
                print(f"[lh_p{p:02d} s{slots}] exists, skipping: {out}")
                continue
            room = slots - overhead
            fits = lambda s, slots=slots: cart_tokens(s) <= slots  # noqa: E731
            words = max(20, int(room * WORDS_PER_TOKEN))
            best, over, attempts, t0 = "", None, [], time.perf_counter()
            for _ in range(args.attempts):
                text = summarize(client, args.summarizer, record, words, int(room * 2) + 64)
                n = cart_tokens(text)
                attempts.append({"words_asked": words, "words": len(text.split()), "cart_tokens": n})
                if n <= slots and n > cart_tokens(best):
                    best = text
                if n > slots and (over is None or n < cart_tokens(over)):
                    over = text
                if n <= slots and n - overhead >= MIN_FILL * room:
                    break
                # Rescale the word request toward the room, aiming a little under it.
                words = max(20, int(words * 0.95 * room / max(1, n - overhead)))
            cut = False
            if not best:  # every attempt ran over: trim the shortest one to fit
                best, cut = cut_to_fit(over, fits), True
            n = cart_tokens(best)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "patient": p, "slots": slots, "summarizer": args.summarizer, "model": args.model,
                "cart_tokens": n, "summary_tokens": n - overhead, "room": room,
                "record_tokens": cart_tokens(record), "cut": cut, "attempts": attempts,
                "seconds": time.perf_counter() - t0, "summary": best,
            }, indent=2), encoding="utf-8")
            print(f"[lh_p{p:02d} s{slots}] {n}/{slots} cartridge tokens, {len(attempts)} attempts"
                  + (" (cut)" if cut else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
