from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class SearchConfig:
    use_bm25: bool = True
    use_reranker: bool = False
    top_k: int = 5
    candidate_k: int = 50
    rrf_k: int = 60
    use_query_rewrite: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __post_init__(self) -> None:
        for name in ("use_bm25", "use_reranker", "use_query_rewrite"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(self.candidate_k, int) or self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be an integer greater than or equal to top_k")
        if not isinstance(self.rrf_k, int) or self.rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SearchConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown search config keys: {', '.join(sorted(unknown))}")
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> "SearchConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked ID lists using standard RRF: sum(1 / (k + 1-based rank))."""
    if k < 1:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        rank = 0
        for item_id in ranking:
            if item_id in seen:
                continue
            seen.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def rewrite_query(query: str) -> str:
    """Small, deterministic expansion hook; disabled by default."""
    expansions = {
        "pto": "paid time off leave",
        "sso": "single sign on authentication",
        "2fa": "two factor authentication multifactor",
        "it": "information technology",
        "hr": "human resources people",
    }
    terms = tokenize(query)
    additions = [expansions[t] for t in terms if t in expansions]
    return query if not additions else query + " " + " ".join(additions)


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class SentenceTransformersCrossEncoder:
    """Lazy adapter around sentence-transformers' trained CrossEncoder model."""
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers to enable the cross-encoder reranker") from exc
        self.model = CrossEncoder(model_name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        pairs = [(query, passage) for passage in passages]
        predictions = self.model.predict(pairs, show_progress_bar=False)
        return [float(value) for value in predictions.reshape(-1)]


class TokenInteractionReranker:
    """Offline development fallback that scores query/passage token interactions."""
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        query_terms = tokenize(query)
        qset = set(query_terms)
        qbigrams = set(zip(query_terms, query_terms[1:]))
        scores = []
        for passage in passages:
            terms = tokenize(passage)
            counts = Counter(terms)
            overlap = sum(min(counts[t], query_terms.count(t)) for t in qset)
            exact = sum(1 for a, b in qbigrams for i in range(len(terms) - 1) if terms[i] == a and terms[i + 1] == b)
            scores.append(float(overlap + 2 * exact + (3 if query.lower() in passage.lower() else 0)))
        return scores


class HybridRetriever:
    """In-memory sparse-vector cosine + BM25 retrieval over indexed JSONL chunks."""
    def __init__(self, chunks: Sequence[dict[str, Any]], config: SearchConfig | None = None,
                 reranker: Reranker | None = None, backend: str = "cross-encoder"):
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks = list(chunks)
        self.config = config or SearchConfig()
        self.reranker = reranker
        self.backend = backend
        self.tokens = [tokenize(row["text"]) for row in self.chunks]
        self.lengths = [len(doc) for doc in self.tokens]
        self.avgdl = sum(self.lengths) / len(self.lengths) or 1.0
        self.doc_tf = [Counter(doc) for doc in self.tokens]
        self.df: Counter[str] = Counter()
        for tf in self.doc_tf:
            self.df.update(tf.keys())
        self.idf = {term: math.log(1 + (len(self.chunks) - freq + 0.5) / (freq + 0.5))
                    for term, freq in self.df.items()}
        self.tfidf = []
        for tf in self.doc_tf:
            vec = {term: (1 + math.log(count)) * math.log(1 + len(self.chunks) / (1 + self.df[term]))
                   for term, count in tf.items()}
            norm = math.sqrt(sum(value * value for value in vec.values())) or 1.0
            self.tfidf.append({term: value / norm for term, value in vec.items()})

    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs: Any) -> "HybridRetriever":
        chunks = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(chunks, **kwargs)

    def _vector_search(self, query: str, limit: int) -> list[int]:
        terms = Counter(tokenize(query))
        vec = {term: (1 + math.log(count)) * math.log(1 + len(self.chunks) / (1 + self.df.get(term, 0)))
               for term, count in terms.items()}
        norm = math.sqrt(sum(value * value for value in vec.values())) or 1.0
        vec = {term: value / norm for term, value in vec.items()}
        scores = [sum(weight * doc.get(term, 0.0) for term, weight in vec.items()) for doc in self.tfidf]
        return sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunks[i]["chunk_id"]))[:limit]

    def _bm25_search(self, query: str, limit: int) -> list[int]:
        terms = tokenize(query)
        scores = []
        for i, tf in enumerate(self.doc_tf):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + 1.5 * (1 - 0.75 + 0.75 * self.lengths[i] / self.avgdl)
                score += self.idf[term] * (freq * (1.5 + 1) / denom)
            scores.append(score)
        return sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunks[i]["chunk_id"]))[:limit]

    def search(self, query: str) -> dict[str, Any]:
        started = time.perf_counter()
        effective_query = rewrite_query(query) if self.config.use_query_rewrite else query
        candidates_n = min(self.config.candidate_k, len(self.chunks))
        vector_rank = self._vector_search(effective_query, candidates_n)
        ranked: list[tuple[int, float]]
        if self.config.use_bm25:
            bm25_rank = self._bm25_search(effective_query, candidates_n)
            fused = reciprocal_rank_fusion(
                [[self.chunks[i]["chunk_id"] for i in vector_rank],
                 [self.chunks[i]["chunk_id"] for i in bm25_rank]], self.config.rrf_k)
            by_id = {chunk["chunk_id"]: i for i, chunk in enumerate(self.chunks)}
            ranked = [(by_id[item_id], score) for item_id, score in fused[:candidates_n]]
        else:
            ranked = [(i, 1.0 / rank) for rank, i in enumerate(vector_rank, 1)]
        reranker_backend = "disabled"
        if self.config.use_reranker:
            if self.reranker is None:
                if self.backend == "cross-encoder":
                    self.reranker = SentenceTransformersCrossEncoder(self.config.reranker_model)
                elif self.backend == "local-pair":
                    self.reranker = TokenInteractionReranker()
                else:
                    raise ValueError(f"unknown reranker backend: {self.backend}")
            selected = ranked[:candidates_n]
            passages = [self.chunks[i]["text"] for i, _ in selected]
            scores = self.reranker.score(effective_query, passages)
            if len(scores) != len(selected):
                raise ValueError("reranker must return one score per passage")
            ranked = [(row[0], score) for row, score in sorted(zip(selected, scores), key=lambda pair: (-pair[1], pair[0][0]))]
            reranker_backend = type(self.reranker).__name__
        elapsed_ms = (time.perf_counter() - started) * 1000
        return {"query": query, "rewritten_query": effective_query,
                "results": [self.chunks[i] for i, _ in ranked[:self.config.top_k]],
                "latency_ms": elapsed_ms, "reranker_backend": reranker_backend}


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SearchConfig:
    values: dict[str, Any] = {}
    if path:
        values.update(json.loads(Path(path).read_text(encoding="utf-8")))
    env_map = {"use_bm25": "USE_BM25", "use_reranker": "USE_RERANKER", "top_k": "TOP_K",
               "candidate_k": "CANDIDATE_K", "rrf_k": "RRF_K", "use_query_rewrite": "USE_QUERY_REWRITE",
               "reranker_model": "RERANKER_MODEL"}
    for key, env_key in env_map.items():
        if env_key in os.environ:
            raw = os.environ[env_key]
            if key in {"use_bm25", "use_reranker", "use_query_rewrite"}:
                if raw.lower() not in {"true", "false"}:
                    raise ValueError(f"{env_key} must be true or false")
                values[key] = raw.lower() == "true"
            elif key in {"top_k", "candidate_k", "rrf_k"}:
                values[key] = int(raw)
            else:
                values[key] = raw
    if overrides:
        values.update(overrides)
    return SearchConfig.from_dict(values)
