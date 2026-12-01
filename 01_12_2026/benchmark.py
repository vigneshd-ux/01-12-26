from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from hybrid_search import HybridRetriever, SearchConfig

ROOT = Path(__file__).parent


def run(index: Path, questions_path: Path, configs_path: Path, reranker_backend: str) -> list[dict]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    config_values = json.loads(configs_path.read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for name, raw_config in config_values.items():
        config = SearchConfig.from_dict(raw_config)
        retriever = HybridRetriever(chunks, config, backend=reranker_backend)
        # Warm parsing/scoring once so initialization is not conflated with query latency.
        retriever.search(questions[0]["question"])
        latencies = []
        hits = 0
        for sample in questions:
            started = time.perf_counter()
            output = retriever.search(sample["question"])
            latencies.append((time.perf_counter() - started) * 1000)
            if any(row["metadata"]["source"] == sample["source"] for row in output["results"]):
                hits += 1
        results.append({"configuration": name, "hit_at_5": hits / len(questions),
                        "hits": hits, "questions": len(questions),
                        "latency_ms": statistics.mean(latencies),
                        "reranker_backend": (reranker_backend if config.use_reranker else "disabled")})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "index/chunks.jsonl")
    parser.add_argument("--questions", type=Path, default=ROOT / "evaluation/questions.json")
    parser.add_argument("--configs", type=Path, default=ROOT / "evaluation/configs.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/results.json")
    parser.add_argument("--reranker-backend", choices=("cross-encoder", "local-pair"), default="local-pair",
                        help="Use trained CrossEncoder model, or offline lexical pair-interaction fallback")
    args = parser.parse_args()
    results = run(args.index, args.questions, args.configs, args.reranker_backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Configuration | Hit@5 | Latency (ms/query) | Reranker")
    for row in results:
        print(f"{row['configuration']} | {row['hits']}/{row['questions']} ({row['hit_at_5']:.0%}) | "
              f"{row['latency_ms']:.2f} | {row['reranker_backend']}")
    # On equal hit rate, prefer hybrid retrieval for its independent lexical signal,
    # then prefer the faster option (which keeps reranking off by default).
    best = max(results, key=lambda row: (row["hit_at_5"], row["configuration"].startswith("hybrid_" ) or row["configuration"] == "hybrid",
                                         -row["latency_ms"]))
    print(f"Recommended default: {best['configuration']}")


if __name__ == "__main__":
    main()
