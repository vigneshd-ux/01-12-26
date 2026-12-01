"""Run RAGAS metrics on the 20-question golden set using an OpenAI judge."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_ragas_metrics():
    # RAGAS 0.3.9 imports this optional integration at module import time;
    # langchain-community 0.4 removed it. The RAGAS run below uses OpenAI only.
    try:
        vertex_module_exists = importlib.util.find_spec("langchain_community.chat_models.vertexai") is not None
    except ModuleNotFoundError:
        vertex_module_exists = False
    if not vertex_module_exists:
        module_name = "langchain_community.chat_models.vertexai"
        module = types.ModuleType(module_name)
        module.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[module_name] = module
    from openai import AsyncOpenAI, OpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    llm = llm_factory("gpt-4o-mini", client=AsyncOpenAI())
    embeddings = OpenAIEmbeddings(client=OpenAI(), model="text-embedding-3-small")
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=1),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }
    return metrics


def sample_for_config(config: dict[str, Any], golden: list[dict[str, str]]) -> list[dict[str, Any]]:
    from api import ExtractiveAnswerer, sources_from_results, validate_citations
    from hybrid_search import HybridRetriever, SearchConfig

    chunks = [json.loads(line) for line in (ROOT / "index/chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    retriever = HybridRetriever(chunks, SearchConfig.from_dict(config))
    answerer = ExtractiveAnswerer()
    samples = []
    for case in golden:
        retrieved = retriever.search(case["question"])["results"]
        sources = sources_from_results(retrieved)
        if sources:
            draft = answerer.answer(case["question"], sources)
            response, _ = validate_citations(draft.answer, sources)
            contexts = [source.snippet for source in sources]
        else:
            response = "I couldn't find a relevant source for that question."
            contexts = []
        samples.append({
            "user_input": case["question"],
            "response": response,
            "reference": case["reference"],
            "retrieved_contexts": contexts,
            "expected_source": case["expected_source"],
            "hit_at_5": any(row["metadata"]["source"] == case["expected_source"] for row in retrieved),
        })
    return samples


async def score_samples(samples: list[dict[str, Any]], metrics: dict[str, Any]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    async def score_with_backoff(score_call):
        # Keep calls sequential and back off when a provider rate limit is returned.
        for attempt, delay in enumerate((0, 5, 15, 30), start=1):
            if delay:
                await asyncio.sleep(delay)
            try:
                return await score_call()
            except Exception as exc:
                rate_limited = (
                    type(exc).__name__ == "RateLimitError"
                    or "RateLimit" in str(type(exc))
                    or "RateLimitError" in str(exc)
                    or "rate_limit_exceeded" in str(exc)
                )
                cause = exc.__cause__ or exc.__context__
                while cause is not None:
                    rate_limited = rate_limited or "RateLimit" in type(cause).__name__
                    cause = cause.__cause__ or cause.__context__
                for failed in getattr(exc, "failed_attempts", ()):
                    inner = getattr(failed, "exception", None)
                    rate_limited = rate_limited or (inner is not None and "RateLimit" in type(inner).__name__)
                if not rate_limited or attempt == 4:
                    raise
        raise RuntimeError("unreachable")

    per_question = []
    for sample in samples:
        scores: dict[str, float] = {}
        for name, metric in metrics.items():
            if name == "faithfulness":
                result = await score_with_backoff(lambda: metric.ascore(
                    user_input=sample["user_input"], response=sample["response"],
                    retrieved_contexts=sample["retrieved_contexts"]))
            elif name == "answer_relevancy":
                result = await score_with_backoff(lambda: metric.ascore(
                    user_input=sample["user_input"], response=sample["response"]))
            else:
                result = await score_with_backoff(lambda: metric.ascore(
                    user_input=sample["user_input"], reference=sample["reference"],
                    retrieved_contexts=sample["retrieved_contexts"]))
            scores[name] = float(result.value)
            await asyncio.sleep(1)
        per_question.append({**sample, "metrics": scores})
    means = {name: sum(row["metrics"][name] for row in per_question) / len(per_question)
             for name in metrics}
    means["hit_at_5"] = sum(row["hit_at_5"] for row in per_question) / len(per_question)
    return means, per_question


async def run() -> dict[str, Any]:
    import os

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set; RAGAS requires an evaluator LLM and embeddings")
    cases = json.loads((ROOT / "evaluation/golden_20.json").read_text(encoding="utf-8"))
    metrics = load_ragas_metrics()
    configs = {
        "before_vector_only": {"use_bm25": False, "use_reranker": False, "top_k": 5, "candidate_k": 50},
        "after_hybrid": {"use_bm25": True, "use_reranker": False, "top_k": 5, "candidate_k": 50},
    }
    output: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ragas_version": "0.3.9",
        "evaluator_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
        "dataset": "evaluation/golden_20.json",
        "question_count": len(cases),
        "target_faithfulness": 0.85,
        "runs": {},
    }
    for name, config in configs.items():
        samples = sample_for_config(config, cases)
        summary, detailed = await score_samples(samples, metrics)
        output["runs"][name] = {"config": config, "summary": summary, "questions": detailed}
        print(name, json.dumps(summary, sort_keys=True))
    (ROOT / "evaluation/ragas_results.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n",
                                                       encoding="utf-8")
    return output


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except Exception as exc:
        # Do not persist or echo provider exception text: it can contain credential details.
        failure = {
            "status": "blocked",
            "error_type": type(exc).__name__,
            "message": "RAGAS could not reach a usable evaluator. Check the configured provider credential and network, then rerun.",
            "dataset": "evaluation/golden_20.json",
            "question_count": 20,
            "target_faithfulness": 0.85,
        }
        (ROOT / "evaluation/ragas_results.json").write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        print("RAGAS evaluation blocked: evaluator request failed; provider details were suppressed.", file=sys.stderr)
        raise SystemExit(2) from None
