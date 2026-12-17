"""Exact-budget clinical evidence selection policies.

Implements:
- ``full_input``: retain the entire masked discharge summary
- ``head_tail``: 65%/35% positional truncation with ``[NOTE_MIDDLE_TRUNCATED]``
- ``task_aware``: sentence/line scoring via lexical coverage, BM25, or CPU
  ``all-MiniLM-L6-v2`` cosine similarity against predefined outcome vocabularies
- ``random_chunks``: deterministic random-order sentence control (3 seeds)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
import random
import re

from slm4mhealth.config import TASK_BUDGETS, TASK_SELECTORS

VERSION = "retrieval-v1"
TRUNCATION_MARKER = "\n[NOTE_MIDDLE_TRUNCATED]\n"

TASK_TERMS: dict[str, str] = {
    "mortality": (
        "shock sepsis respiratory failure ventilation vasopressor hypotension "
        "organ renal cardiac arrest infection oxygen lactate intensive critical"
    ),
    "readmission": (
        "chronic prior admissions medication adherence support home followup "
        "follow-up outpatient recurrent comorbid diabetes dialysis heart failure social"
    ),
    "los": (
        "ventilation procedure surgery complications infection mobility "
        "rehabilitation oxygen dialysis intensive support recovery organ failure"
    ),
}


@dataclass(frozen=True)
class Selection:
    text: str
    spans: tuple[tuple[int, int], ...]
    original_tokens: int
    retained_tokens: int
    policy_version: str = VERSION


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def chunks(note: str) -> list[tuple[int, int]]:
    """Split a discharge summary into line/sentence character spans."""
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", note):
        start = line.start()
        for boundary in re.finditer(r"(?<=[.!?])\s+|$", line.group()):
            end = line.start() + boundary.start()
            if note[start:end].strip():
                spans.append((start, end))
            start = line.start() + boundary.end()
    return spans


@lru_cache(maxsize=8)
def _tokenizer_spec(tokenizer):
    if not hasattr(tokenizer, "backend_tokenizer"):
        return None
    return json.loads(tokenizer.backend_tokenizer.to_str())


class ExactCounter:
    """Fast exact token counter certified against the receiving tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.spec = _tokenizer_spec(tokenizer)
        self.cache: dict[str, int] = {}
        self.parts: dict[str, int] = {}
        self.mode = "fallback"
        if self.spec:
            added = self.spec["added_tokens"]
            newline = [t for t in added if "\n" in t["content"]]
            if (
                self.spec["normalizer"] == {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}
                and any(t["content"] == "\n" for t in newline)
                and all(
                    set(t["content"]) == {"\n"}
                    and not t["lstrip"]
                    and not t["rstrip"]
                    and not t["single_word"]
                    for t in newline
                )
                and not any(t["lstrip"] or t["rstrip"] for t in added)
            ):
                self.mode = "newline"
            elif (
                self.spec["model"]["type"] == "BPE"
                and self.spec["model"].get("dropout") is None
                and self.spec["normalizer"] == {"type": "NFC"}
                and self.spec["pre_tokenizer"]["type"] == "Sequence"
            ):
                self.mode = "pretokens"
                self.added_pattern = re.compile(
                    "|".join(re.escape(t["content"]) for t in added)
                )

    def __call__(self, text: str) -> int:
        if self.mode == "newline":
            parts = text.split("\n")
            if any(not p for p in parts):
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            for p in parts:
                if p not in self.parts:
                    self.parts[p] = len(self.tokenizer.encode(p, add_special_tokens=False))
            return sum(self.parts[p] for p in parts) + len(parts) - 1
        if self.mode == "pretokens" and not self.added_pattern.search(text):
            backend = self.tokenizer.backend_tokenizer
            normalized = backend.normalizer.normalize_str(text)
            total = 0
            for piece, _ in backend.pre_tokenizer.pre_tokenize_str(normalized):
                if piece not in self.cache:
                    self.cache[piece] = len(backend.model.tokenize(piece))
                total += self.cache[piece]
            return total
        return len(self.tokenizer.encode(text, add_special_tokens=False))


@lru_cache(maxsize=1)
def semantic_encoder():
    """Load the CPU sentence encoder (``all-MiniLM-L6-v2``).

    Respects ``SLM4MHEALTH_MINILM_PATH`` if set for offline cluster environments;
    otherwise loads ``sentence-transformers/all-MiniLM-L6-v2`` from Hugging Face Hub
    (or the local Hugging Face cache).
    """
    from sentence_transformers import SentenceTransformer

    local_override = os.environ.get("SLM4MHEALTH_MINILM_PATH")
    if local_override:
        return SentenceTransformer(local_override, device="cpu", local_files_only=True)
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def score_chunks(texts: list[str], task: str, method: str) -> list[float]:
    query = words(TASK_TERMS[task])
    if method == "lexical":
        return [len(words(t) & query) / max(1, len(query)) for t in texts]
    if method == "bm25":
        documents = [Counter(re.findall(r"[a-z]+", t.lower())) for t in texts]
        lengths = [sum(d.values()) for d in documents]
        average = sum(lengths) / max(1, len(lengths)) or 1.0
        df = Counter(w for d in documents for w in d)
        return [
            sum(
                math.log(1 + (len(documents) - df[w] + 0.5) / (df[w] + 0.5))
                * d[w]
                * 2.2
                / (d[w] + 1.2 * (0.25 + 0.75 * length / average))
                for w in query
                if d[w]
            )
            for d, length in zip(documents, lengths)
        ]
    if method == "semantic":
        import numpy as np

        encoder = semantic_encoder()
        windows: list[str] = []
        owners: list[int] = []
        for i, text in enumerate(texts):
            ids = encoder.tokenizer.encode(text, add_special_tokens=False)
            for offset in range(0, max(1, len(ids)), 224):
                windows.append(encoder.tokenizer.decode(ids[offset : offset + 254]))
                owners.append(i)
                if offset + 254 >= len(ids):
                    break
        emb = encoder.encode(
            [TASK_TERMS[task]] + windows,
            normalize_embeddings=True,
            batch_size=64,
            show_progress_bar=False,
        )
        similarities = emb[1:] @ emb[0]
        result = np.full(len(texts), -np.inf)
        for owner, value in zip(owners, similarities):
            result[owner] = max(result[owner], float(value))
        return result.tolist()
    raise ValueError(f"Unsupported relevance method: {method}")


def select_task_aware(
    note: str,
    task: str,
    tokenizer,
    budget: int,
    method: str | None = None,
) -> Selection:
    """Rank sentences/lines by task relevance, greedily fill budget, and restore order."""
    method = method or TASK_SELECTORS[task]
    if task not in TASK_TERMS or method not in {"lexical", "bm25", "semantic"}:
        raise ValueError(f"Unknown task ({task}) or relevance method ({method})")
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")

    original = len(tokenizer.encode(note, add_special_tokens=False))
    if original <= budget:
        return Selection(note, ((0, len(note)),) if note else (), original, original, VERSION)

    spans = chunks(note)
    texts = [note[a:b] for a, b in spans]
    relevance = score_chunks(texts, task, method)
    ranking = sorted(range(len(spans)), key=lambda i: (-relevance[i], spans[i][0]))
    counter = ExactCounter(tokenizer)
    chosen: list[int] = []

    def assemble(indices: list[int]) -> str:
        return "\n".join(texts[i] for i in sorted(indices))

    for i in ranking:
        if counter(assemble(chosen + [i])) <= budget:
            chosen.append(i)
    output = assemble(chosen)
    actual = len(tokenizer.encode(output, add_special_tokens=False))
    if actual != counter(output) or actual > budget:
        raise RuntimeError("Exact tokenizer decomposition invariant failed")
    return Selection(output, tuple(spans[i] for i in sorted(chosen)), original, actual, VERSION)


def head_tail(note: str, tokenizer, budget: int) -> tuple[str, int, bool]:
    """65%/35% positional crop with truncation marker counted inside the budget."""
    if type(budget) is not int or budget < 1:
        raise ValueError("A positive token budget is required")
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    ids = encode(note)
    if len(ids) <= budget:
        return note, len(ids), False
    keep = max(0, budget - len(encode(TRUNCATION_MARKER)))
    while keep > 0:
        h = int(keep * 0.65)
        t = keep - h
        text = (
            (tokenizer.decode(ids[:h], skip_special_tokens=True) if h else "")
            + TRUNCATION_MARKER
            + (tokenizer.decode(ids[-t:], skip_special_tokens=True) if t else "")
        )
        length = len(encode(text))
        if length <= budget:
            return text, length, True
        keep -= max(1, length - budget)
    raise ValueError("Budget cannot hold the head-tail crop marker")


def random_chunks(
    note: str,
    tokenizer,
    budget: int,
    seed: int,
    record_id: str,
) -> tuple[str, int]:
    """Deterministic random-order sentence control preserving exact token budget."""
    original = len(tokenizer.encode(note, add_special_tokens=False))
    if original <= budget:
        return note, original
    spans = chunks(note)
    texts = [note[a:b] for a, b in spans]
    order = list(range(len(spans)))
    stable = int(hashlib.sha256(f"{seed}:{record_id}".encode()).hexdigest()[:16], 16)
    random.Random(stable).shuffle(order)
    chosen: list[int] = []
    counter = ExactCounter(tokenizer)
    assemble = lambda ii: "\n".join(texts[i] for i in sorted(ii))
    for i in order:
        if counter(assemble(chosen + [i])) <= budget:
            chosen.append(i)
    result = assemble(chosen)
    retained = len(tokenizer.encode(result, add_special_tokens=False))
    assert retained <= budget
    return result, retained


def apply_input_policy(
    note: str,
    task: str,
    policy: str,
    tokenizer,
    budget: int | None = None,
    method: str | None = None,
    selection_seed: int = 42,
    record_id: str = "",
) -> tuple[str, int, int]:
    """Apply an input policy and return ``(selected_text, original_tokens, retained_tokens)``."""
    original = len(tokenizer.encode(note, add_special_tokens=False))
    if policy == "full_input":
        return note, original, original
    cap = budget if budget is not None else TASK_BUDGETS[task]
    if policy == "head_tail":
        text, retained, _ = head_tail(note, tokenizer, cap)
        return text, original, retained
    if policy == "task_aware":
        sel = select_task_aware(note, task, tokenizer, cap, method=method)
        return sel.text, original, sel.retained_tokens
    if policy == "random_chunks":
        text, retained = random_chunks(note, tokenizer, cap, selection_seed, record_id)
        return text, original, retained
    raise ValueError(f"Unsupported input policy: {policy}")
