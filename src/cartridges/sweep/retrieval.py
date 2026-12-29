"""Per-question BM25 retrieval of record passages, packed into a fixed slot budget.

The retrieval baseline builds one cartridge per question instead of one per patient: the record
is split into short passages at line breaks, BM25 ranks them against the question and its
options, and the best ones are kept, in record order, until the context prompt fills the slots.
BM25 runs on the CPU, so it adds nothing to the per-chip memory budget.

With reranking, BM25's top candidates are reordered by the same (quantized) model: each passage
is scored by how likely the question is after it. That adds compute but no memory.
"""

import math
import re
from collections import Counter
from collections.abc import Callable

_WORD = re.compile(r"\w+")


def terms(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def split_passages(text: str, num_tokens: Callable[[str], int], target: int = 128) -> list[str]:
    """Consecutive lines grouped into passages of about ``target`` tokens.

    A passage ends at a line break once it reaches ``target`` tokens. A single line longer than
    ``target`` is split at words. Joining the passages with "\\n" gives back the record, except
    that a split line gains line breaks where it was cut.
    """
    pieces: list[str] = []
    for line in text.split("\n"):
        if num_tokens(line) <= target:
            pieces.append(line)
            continue
        words, cur = line.split(" "), []
        for w in words:
            if cur and num_tokens(" ".join(cur + [w])) > target:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(w)
        pieces.append(" ".join(cur))
    passages, cur, cur_tokens = [], [], 0
    for piece in pieces:
        n = num_tokens(piece) + 1
        if cur and cur_tokens + n > target:
            passages.append("\n".join(cur))
            cur, cur_tokens = [], 0
        cur.append(piece)
        cur_tokens += n
    if cur:
        passages.append("\n".join(cur))
    return passages


class BM25:
    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(terms(p)) for p in passages]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = set(terms(query))
        out = []
        for d, length in zip(self.docs, self.lens):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            out.append(sum(self.idf[t] * d[t] * (self.k1 + 1) / (d[t] + norm)
                           for t in q if t in d))
        return out


def select(passages: list[str], scores: list[float], fits: Callable[[str], bool]) -> list[int]:
    """Highest-scoring passages that fit together, returned in record order.

    Goes down the ranking and keeps each passage whose addition still fits, so a long passage
    that does not fit is skipped and shorter, lower-ranked ones can fill the rest.
    """
    chosen: list[int] = []
    for i in sorted(range(len(passages)), key=lambda i: (-scores[i], i)):
        if scores[i] <= 0:
            break
        trial = sorted(chosen + [i])
        if fits(join(passages, trial)):
            chosen = trial
    return chosen


def join(passages: list[str], idx: list[int]) -> str:
    return "\n\n".join(passages[i] for i in idx)


def top_candidates(scores: list[float], k: int) -> list[int]:
    """Indices of the ``k`` best-scoring passages with a positive score, best first."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return [i for i in order if scores[i] > 0][:k]


def rank_scores(n: int, order: list[int]) -> list[float]:
    """Scores that make ``select`` follow ``order``: n - rank for listed passages, 0 for the rest."""
    out = [0.0] * n
    for r, i in enumerate(order):
        out[i] = float(len(order) - r)
    return out


def query_logprob(model, tokenizer, passage: str, query: str, device) -> float:
    """Summed log-probability of ``query`` after ``passage``: how well the passage predicts it.

    Plain text, no chat template. The query is the same for every passage of a question, so the
    sums are comparable across passages without length normalization.
    """
    import torch

    p_ids = tokenizer.encode(passage + "\n\n", add_special_tokens=False)
    q_ids = tokenizer.encode(query, add_special_tokens=False)
    ids = torch.tensor([p_ids + q_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, len(p_ids) - 1:-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(1, ids[0, len(p_ids):, None]).sum().item()
