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

| Model | Peak WS | Private |
|---|---|---|
| Q4_K_M | 529 | 579 |
| IQ4_XS | 503 | 551 |
| IQ4_NL | 511 | 564 |

These tables are in MiB (2^20 bytes). The sweep budget uses 1 MB = 10^6 bytes (`src/cartridges/sweep/budget.py`), so 500 MB = 477 MiB. No configuration got the whole process under budget. The best was IQ4_XS lean at 503 MiB = 527 MB, about 27 MB over. Weights plus KV alone fit the budget; the rest is the llama.cpp runtime and compute buffers.
