import pytest
import torch
from torch import nn

from cartridges.core import TrainableKVCartridge
from cartridges.sweep.fake_quant import analytic_weight_bytes, fake_quantize_, quant_dequant
from cartridges.sweep.kv_quant import kv_bytes_per_slot, with_kv_precision
from cartridges.sweep.longhealth import eval_items, score


class _TiedLM(nn.Module):
    def __init__(self, vocab=512, hidden=256):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head


@pytest.mark.parametrize("bits,max_rel", [(8, 0.01), (4, 0.15)])
def test_quant_dequant_error(bits, max_rel):
    torch.manual_seed(0)
    w = torch.randn(64, 512)
    deq = quant_dequant(w, bits, 128)
    assert deq.dtype == w.dtype and deq.shape == w.shape
    assert ((deq - w).norm() / w.norm()).item() < max_rel


def test_quant_dequant_levels_and_zero():
    torch.manual_seed(0)
    w = torch.randn(4, 128)
    w[0, 5] = 0.0
    deq = quant_dequant(w, 4, 128)
    assert deq[0, 5].item() == 0.0
    assert all(len(torch.unique(row)) <= 16 for row in deq)


def test_quant_dequant_rejects_bad_group():
    with pytest.raises(ValueError):
        quant_dequant(torch.randn(4, 100), 4, 128)


def test_fake_quantize_includes_tied_embedding():
    torch.manual_seed(0)
    model = _TiedLM()
    before = model.embed.weight.detach().clone()
    norm_before = model.norm.weight.detach().clone()
    report = fake_quantize_(model, "int4", 128)
    assert model.lm_head.weight is model.embed.weight
    assert report["embedding_tied"]
    assert report["quantized_tensors"] == 2
    assert not torch.equal(model.embed.weight, before)
    assert torch.equal(model.norm.weight, norm_before)


def test_analytic_weight_bytes():
    model = _TiedLM(vocab=512, hidden=256)
    q_params = 512 * 256 + 256 * 256
    other = 2 * 256
    r4 = analytic_weight_bytes(model, "int4", 128)
    assert r4["quantized_params"] == q_params
    assert r4["embedding_params"] == 512 * 256
    assert r4["weight_bytes"] == int(q_params / 2 + (q_params // 128) * 4 + other * 2)
    assert analytic_weight_bytes(model, "bf16", 128)["weight_bytes"] == (q_params + other) * 2


@pytest.mark.parametrize("layers,heads,dim,expected", [
    (36, 8, 128, 147456),   # Qwen3-8B
    (28, 8, 128, 114688),   # Qwen3-0.6B
    (18, 1, 256, 18432),    # Gemma 3 270M
])
def test_kv_bytes_per_slot(layers, heads, dim, expected):
    assert kv_bytes_per_slot(layers, heads, dim, "bf16") == expected
    assert kv_bytes_per_slot(layers, heads, dim, "int8") == 2 * layers * heads * (dim + 2)


def test_int8_kv_roundtrip():
    torch.manual_seed(0)
    keys = [torch.randn(1, 2, 16, 64, dtype=torch.bfloat16) for _ in range(3)]
    values = [torch.randn(1, 2, 16, 64, dtype=torch.bfloat16) for _ in range(3)]
    cart = TrainableKVCartridge(keys=keys, values=values, num_frozen_tokens=1)
    q = with_kv_precision(cart, "int8")
    assert q.num_tokens == 16 and q.num_frozen_tokens == 1
    k0, _ = cart.layer(0)
    qk0, _ = q.layer(0)
    assert qk0.dtype == k0.dtype and qk0.shape == k0.shape
    assert ((qk0.float() - k0.float()).norm() / k0.float().norm()).item() < 0.02
    assert with_kv_precision(cart, "bf16") is cart


def _record():
    return {"questions": [
        {"question": "Which drug?", "answer_a": "Aspirin", "answer_b": "Heparin",
         "answer_c": "Insulin", "answer_d": "Morphine", "answer_e": "Warfarin",
         "correct": "Heparin"},
        {"question": "Odd one?", "answer_a": "x", "answer_b": "y", "answer_c": "z",
         "answer_d": "w", "answer_e": "v", "correct": "not an option"},
    ]}


def test_eval_items():
    items = eval_items(_record(), 1)
    assert items[0]["correct_letter"] == "B" and items[0]["id"] == "lh_p01_q00"
    assert "B) Heparin" in items[0]["prompt"]
    assert items[0]["prompt"].endswith("single correct option.")
    assert items[1]["correct_letter"] is None


@pytest.mark.parametrize("answer,choice,hit", [
    ("B) Heparin", "B", True),
    ("(B)", "B", True),
    ("**B) Heparin**", "B", True),
    ("The correct answer is: **B) Heparin**", "B", True),
    ("The answer is heparin.", "B", True),
    ("Bleeding risk", None, False),
    # explanation that walks through the correct option after a wrong pick
    ("**Correct Answer: A) Aspirin**\nHeparin (B) is not given.", "A", False),
    ("Aspirin is standard; heparin is not.", "A", False),
    ("Based on the information provided, none of the options is accurate.", None, False),
    # formats seen from Qwen3-0.6B on the cluster
    ("**Answer: B**  \n**Text:**  \nHeparin", "B", True),
    ("**Correct Option: D**  \n**Text:**", "D", False),
    ("**Answer:**\n\n**B**  \n**Heparin.**", "B", True),
    ("**Answer: A)** Aspirin  \n**Answer: B)** Heparin", "A", False),
    ("**Correct answer: A)** Aspirin was discontinued.", "A", False),
    ("**A** Aspirin", "A", False),
    ("The answer is B because heparin.", "B", True),
    ("Answer: Heparin", "B", True),
])
def test_score_uses_chosen_option(answer, choice, hit):
    s = score(answer, eval_items(_record(), 1)[0])
    assert s["choice"] == choice and s["choice_hit"] is hit


class _StubClient:
    """Answers each generation request with up to the requested number of new Q/A lines whose
    answers are words from the passage in the prompt."""

    def __init__(self, **_):
        self.asked: dict[str, int] = {}

    def chat(self, messages, **_):
        import re
        from types import SimpleNamespace
        prompt = messages[-1]["content"]
        passage = prompt.split("Passage:\n", 1)[1].split("\n\nRound", 1)[0]
        n = int(re.search(r"Generate (\d+) distinct", prompt).group(1))
        words = re.findall(r"w\d+_\d+", passage)
        start = self.asked.get(passage, 0)
        self.asked[passage] = start + n
        lines = [f"What is item {w}? ||| {w}" for w in words[start:start + n]]
        return SimpleNamespace(text="\n".join(lines))

    def close(self):
        pass


@pytest.mark.parametrize("spread", [False, True])
def test_bootstrap_spread_covers_whole_corpus(monkeypatch, tmp_path, spread):
    from cartridges.benchmarks import text_benchmark as tb
    monkeypatch.setattr(tb, "VLLMClient", _StubClient)
    corpus = "\n\n".join(" ".join(f"w{p}_{i}" for i in range(200)) for p in range(10))
    out = tb.generate_bootstrap_questions(corpus_text=corpus, eval_spec=[],
                                          output_path=tmp_path / "q.txt", base_url="x",
                                          api_key="x", num_questions=100, spread=spread)
    passages_hit = {e["expected_answer"].split("_")[0] for e in out}
    assert len(out) == 100
    assert len(passages_hit) == (10 if spread else 5)


def test_bootstrap_spread_redistributes_from_thin_passages(monkeypatch, tmp_path):
    from cartridges.benchmarks import text_benchmark as tb
    monkeypatch.setattr(tb, "VLLMClient", _StubClient)
    rich = [" ".join(f"w{p}_{i}" for i in range(200)) for p in range(5)]
    thin = [" ".join([f"w{p}_{i}" for i in range(3)] + ["filler"] * 200) for p in range(5, 10)]
    out = tb.generate_bootstrap_questions(corpus_text="\n\n".join(rich + thin), eval_spec=[],
                                          output_path=tmp_path / "q.txt", base_url="x",
                                          api_key="x", num_questions=100, spread=True)
    assert len(out) == 100
    assert len({e["expected_answer"].split("_")[0] for e in out}) == 10


def test_score_wrong_label_with_right_text_is_wrong():
    record = {"questions": [{"question": "Q", "answer_a": "Mild paraparesis in the right leg",
                             "answer_b": "Mild paraparesis in the left leg", "correct":
                             "Mild paraparesis in the left leg"}]}
    s = score("**A) Mild paraparesis in the left leg**", eval_items(record, 1)[0])
    assert s["choice"] == "A" and not s["choice_hit"] and s["substring_hit"]


def test_mcq_training_records_match_eval_format():
    from cartridges.sweep.longhealth import ANSWER_INSTRUCTION, mcq_training_records
    examples = [{"question": f"Dose {i}?", "expected_answer": f"{i}.5 mg"} for i in range(10)]
    examples += [{"question": f"Drug {i}?", "expected_answer": f"Drug{chr(65 + i)}"} for i in range(10)]
    records = mcq_training_records(examples, seed=0)
    assert len(records) == 20
    letters = set()
    for ex, rec in zip(examples, records, strict=True):
        lines = rec["user_message"].split("\n")
        assert lines[0] == ex["question"] and rec["user_message"].endswith(ANSWER_INSTRUCTION)
        options = dict(line.split(") ", 1) for line in lines[1:6])
        assert list(options) == ["A", "B", "C", "D", "E"]
        assert len({v.lower() for v in options.values()}) == 5
        letter = rec["assistant_text"].split(")")[0]
        assert options[letter] == ex["expected_answer"]
        # distractors share the answer's numeric / non-numeric kind
        digit = any(c.isdigit() for c in ex["expected_answer"])
        assert all(any(c.isdigit() for c in v) == digit for v in options.values())
        item = {"options": {k: v.lower() for k, v in options.items()},
                "correct_text": ex["expected_answer"].lower(), "correct_letter": letter}
        assert score(rec["assistant_text"], item)["choice_hit"]
        letters.add(letter)
    assert len(letters) >= 4
    assert records == mcq_training_records(examples, seed=0)


def _sweep_run_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "sweep_run.py"
    spec = importlib.util.spec_from_file_location("sweep_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bootstrap_eval_set_and_short_answer_score():
    sr = _sweep_run_module()
    examples = [{"question": f"q{i}", "expected_answer": f"a{i}"} for i in range(100)]
    picked = sr.bootstrap_eval_set(examples, n=5, holdout=16)
    assert [e["question"] for e in picked[:16]] == [f"q{i}" for i in range(16)]
    assert all(e["split"] == "heldout" for e in picked[:16])
    train = [e["question"] for e in picked[16:]]
    assert train[0] == "q16" and train[-1] == "q99" and len(train) == 5
    assert all(e["split"] == "train" for e in picked[16:])

    hit = sr.score_short_answer("Multiple Myeloma.", "multiple myeloma")
    assert hit["exact"] and hit["contains"] and hit["f1"] == 1.0
    part = sr.score_short_answer("IgG kappa multiple myeloma", "multiple myeloma")
    assert not part["exact"] and part["contains"] and 0 < part["f1"] < 1
    miss = sr.score_short_answer("unknown", "Th4")
    assert not miss["exact"] and not miss["contains"] and miss["f1"] == 0.0


def test_select_holdout_and_anchor_drift():
    from cartridges.train.cartridge import _relative_drift, select_holdout

    assert select_holdout(100, 16, "first") == list(range(16))
    spread = select_holdout(100, 16, "spread")
    assert len(spread) == 16 and spread[0] == 0 and spread[-1] == 99
    assert max(b - a for a, b in zip(spread, spread[1:])) <= 7
    assert select_holdout(5, 16, "spread") == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        select_holdout(10, 3, "random")

    p = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    anchor = [p.detach().float().clone()]
    sq = [anchor[0].pow(2).sum()]
    assert float(_relative_drift([p], anchor, sq)) == 0.0
    with torch.no_grad():
        p.add_(1.0)  # every entry doubles: ||p - p0||^2 / ||p0||^2 = 1
    drift = _relative_drift([p], anchor, sq)
    assert abs(float(drift) - 1.0) < 1e-6
    drift.backward()
    assert (p.grad > 0).all()  # gradient descent pulls p back toward the anchor


def test_cartridge_rejects_unequal_layers_and_left_pad():
    from cartridges.core.cartridge import _left_pad

    k_short = torch.randn(1, 1, 3, 4)
    k_full = torch.randn(1, 1, 5, 4)
    with pytest.raises(ValueError, match="same number of slots"):
        TrainableKVCartridge(keys=[k_short, k_full], values=[k_short, k_full])

    padded = _left_pad(k_short, 5)
    assert padded.shape == (1, 1, 5, 4)
    assert torch.equal(padded[..., 2:, :], k_short) and not padded[..., :2, :].any()
    assert _left_pad(k_full, 5) is k_full
    cart = TrainableKVCartridge(keys=[padded, k_full], values=[padded, k_full])
    assert cart.num_tokens == 5


def test_prefix_token_ids_suffix_fills_same_slots():
    from cartridges.core.cartridge import prefix_token_ids

    class CharTok:  # one token per character
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": torch.tensor([[ord(c) for c in text]])}

    tok = CharTok()
    text = "abcdefghijklmnopqrstuvwxyz"
    plain = prefix_token_ids(tok, text, 10)
    assert plain.tolist() == [[ord(c) for c in "abcdefghij"]]
    cut = prefix_token_ids(tok, text, 10, suffix_text="[..]")
    assert cut.tolist() == [[ord(c) for c in "abcdef[..]"]]
    # Record fits: nothing was cut, so no truncation note.
    assert prefix_token_ids(tok, "abc", 10, suffix_text="[..]").tolist() == [[97, 98, 99]]
    with pytest.raises(ValueError, match="no record tokens"):
        prefix_token_ids(tok, text, 4, suffix_text="[..]")


def _ntok(text: str) -> int:
    return len(text.split())


def test_split_passages_roundtrip_and_size():
    from cartridges.sweep.retrieval import split_passages
    lines = [f"line {i} " + "word " * (i % 7) for i in range(60)]
    text = "\n".join(lines)
    passages = split_passages(text, _ntok, target=20)
    assert "\n".join(passages) == text
    assert all(_ntok(p) <= 20 + 8 for p in passages)
    long = "a " * 50
    parts = split_passages(long.strip(), _ntok, target=10)
    assert len(parts) == 5 and all(_ntok(p) == 10 for p in parts)


def test_bm25_ranks_matching_passage_first():
    from cartridges.sweep.retrieval import BM25
    passages = ["the patient had a fever", "rituximab 375 mg was given in 2014",
                "the patient was discharged home"]
    scores = BM25(passages).scores("Which dose of rituximab was given?")
    assert max(range(3), key=scores.__getitem__) == 1
    assert scores[0] == 0 and 0 < scores[2] < scores[1]  # "was" also matches


def test_select_fits_in_record_order():
    from cartridges.sweep.retrieval import join, select
    passages = ["a " * 5, "b " * 30, "c " * 5, "d " * 5]
    scores = [1.0, 3.0, 2.0, 0.0]
    idx = select(passages, scores, lambda t: _ntok(t) <= 12)
    assert idx == [0, 2]  # b too long; d has no match
    assert _ntok(join(passages, idx)) <= 12


def test_eval_items_keep_question_text():
    record = {"questions": [{"question": " What dose? ", "answer_a": "1 mg", "answer_b": "2 mg",
                             "correct": "2 mg"}]}
    item = eval_items(record, 1)[0]
    assert item["question"] == "What dose?"
    assert item["prompt"].startswith(" What dose? \nA) 1 mg")  # prompt unchanged


def test_rerank_order_drives_select():
    from cartridges.sweep.retrieval import rank_scores, select, top_candidates
    bm25 = [0.0, 3.0, 1.0, 2.0, 0.5]
    assert top_candidates(bm25, 3) == [1, 3, 2]
    assert top_candidates(bm25, 10) == [1, 3, 2, 4]  # zero-score passages are never candidates
    # The model prefers 2, then 3, then 1; room for two passages.
    scores = rank_scores(5, [2, 3, 1])
    assert scores == [0.0, 1.0, 3.0, 2.0, 0.0]
    passages = ["a", "b", "c", "d", "e"]
    assert select(passages, scores, lambda t: t.count("\n\n") <= 1) == [2, 3]


def test_query_logprob_sums_query_tokens_only():
    from types import SimpleNamespace

    from cartridges.sweep.retrieval import query_logprob

    class Tok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) % 16 for c in s]

    table = torch.randn(16, 16)

    class LM(nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(logits=table[input_ids])

    tok, passage, query = Tok(), "ab", "cd"
    ids = tok.encode(passage + "\n\n") + tok.encode(query)
    logp = torch.log_softmax(table, dim=-1)
    n = len(tok.encode(passage + "\n\n"))
    want = sum(logp[ids[j - 1], ids[j]].item() for j in range(n, len(ids)))
    assert query_logprob(LM(), tok, passage, query, "cpu") == pytest.approx(want, abs=1e-5)
