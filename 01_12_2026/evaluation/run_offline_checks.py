"""Check expected-source retrieval and citation validation without external services."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import ExtractiveAnswerer, sources_from_results, validate_citations
from hybrid_search import HybridRetriever, SearchConfig


def main() -> None:
    golden = json.loads((ROOT / "evaluation/golden_20.json").read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in (ROOT / "index/chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = []
    for name, use_bm25 in (("vector_only", False), ("hybrid_rrf", True)):
        retriever = HybridRetriever(chunks, SearchConfig(use_bm25=use_bm25, top_k=5, candidate_k=50))
        latencies: list[float] = []
        hits = 0
        valid_citations = 0
        failures = []
        for case in golden:
            started = time.perf_counter()
            results = retriever.search(case["question"])["results"]
            latencies.append((time.perf_counter() - started) * 1000)
            hit = any(row["metadata"]["source"] == case["expected_source"] for row in results)
            hits += int(hit)
            if not hit:
                failures.append({"question": case["question"], "expected_source": case["expected_source"]})
            sources = sources_from_results(results)
            draft = ExtractiveAnswerer().answer(case["question"], sources)
            _, is_valid = validate_citations(draft.answer, sources)
            valid_citations += int(is_valid)
        rows.append({"configuration": name, "question_count": len(golden), "source_hits_at_5": hits,
                     "valid_citations": valid_citations, "mean_latency_ms": statistics.mean(latencies),
                     "failed_sources": failures})
    output = {"dataset": "golden_20.json", "external_llm_used": False, "runs": rows}
    (ROOT / "evaluation/offline_checks.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['configuration']}: source Hit@5 {row['source_hits_at_5']}/{row['question_count']}; "
              f"valid citations {row['valid_citations']}/{row['question_count']}; "
              f"{row['mean_latency_ms']:.2f} ms/query")


if __name__ == "__main__":
    main()
