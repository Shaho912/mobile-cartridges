# LongHealth on real 4-bit Qwen3-0.6B in llama.cpp

Raw results from `scripts/llamacpp_eval.py`. The runs used llama.cpp b13729 (the Windows CPU x64 build of llama-server) on a laptop with an Intel Core 7 150U (10 cores) and 15.7 GB of RAM. The GGUFs are unsloth Qwen3-0.6B. The test set is 19 patients and 380 questions. Answers use greedy decoding.

- `results.jsonl`: one row per (label, condition, slots, question).
- `hf_hits.json`: per-question hits from the HF fake-quant runs (int4 weights, int8 KV, 512 slots), used for the paired tests.
- `analyze.py`: prints accuracy, a paired sign test against HF, and median timings.

Run `python results/llamacpp/analyze.py`.

## Conditions

- `closed`: the question with no record.
- `prefix`: the first 512 tokens of the record.
- `retrieval`: BM25 passages packed into 512 slots. This is the same selection as `--prefix-source retrieval` in `sweep_run.py`.

## Runs

The base server settings were `-fa on -ctk q8_0 -ctv q8_0 -np 1`.

| Label | Model | Server settings | Closed | Prefix 512 | Retrieval 512 |
|---|---|---|---|---|---|
| q4_0 | Q4_0 (382 MB) | default, -c 2048 | 0.245 | 0.297 | 0.487 |
| q4_k_m | Q4_K_M (397 MB) | default, -c 2048 | 0.303 | 0.303 | 0.537 |
| q4_k_m_nocache | Q4_K_M | prompt cache off | | 0.305 | |
| lean_Q4_K_M | Q4_K_M | lean | | | 0.524 |
| lean_IQ4_XS | IQ4_XS (368 MB) | lean | | | 0.532 |
| lean_IQ4_NL | IQ4_NL (382 MB) | lean | | | 0.521 |
| lean_Q3_K_M | Q3_K_M (347 MB) | lean | | | 0.524 |
| lean_Q3_K_S | Q3_K_S (323 MB) | lean | | | 0.492 |

For comparison, HF fake quant at int8 KV scored 0.23 closed, 0.37 prefix, 0.50 retrieval and 0.50 full record.

Lean settings: `-c 1024 -b 64 -ub 64 -cram 0 -lm none` (no mmap). At ctx 1024 one prompt (lh_p11_q18, 1131 tokens) does not fit, so the script records it as a miss (`error: exceeds_context`).

The `mem_*` rows cover only patient 11 (20 questions). They were used to measure memory, not accuracy.

## Whole-process memory (peak working set, MiB)

Measurements for patient 11 retrieval at ctx 1536 with `-cram 0`:

| Model | mmap + repack | mmap, no repack | load + repack | load, no repack |
|---|---|---|---|---|
| Q4_0 | 791 | 539 | 560 | 559 |
| Q4_K_M | 783 | 578 | 578 | 579 |

Lean settings, full 19-patient run (peak working set / private bytes):

| Model | Peak WS (MiB) | Private (MiB) | Peak WS (MB) |
|---|---|---|---|
| Q4_K_M | 529 | 579 | 555 |
| IQ4_NL | 511 | 564 | 536 |
| IQ4_XS | 503 | 551 | 527 |
| Q3_K_M | 482 | 532 | 505 |
| Q3_K_S | 460 | 509 | 482 |

The sweep budget uses 1 MB = 10^6 bytes (`src/cartridges/sweep/budget.py`), so 500 MB = 477 MiB. Only Q3_K_S fits the whole process under budget: 482 MB peak at 0.492 accuracy, tied with HF retrieval (p = 0.92) and HF full record (p = 0.86), and not significantly below the 4-bit lean runs (vs IQ4_XS p = 0.15, vs Q4_K_M p = 0.24). Q3_K_M scores 0.524 but peaks at 505 MB. Weights plus KV alone fit the budget in every case; the rest is the llama.cpp runtime and compute buffers.

The Q3_K_M run was interrupted after 66 questions and resumed with a fresh server; its peak is from the resumed process.
