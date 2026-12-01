from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_search import HybridRetriever, load_config

ROOT = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--config", type=Path, default=ROOT / "config/search_config.json")
    parser.add_argument("--index", type=Path, default=ROOT / "index/chunks.jsonl")
    args = parser.parse_args()
    config = load_config(args.config)
    retriever = HybridRetriever.from_jsonl(args.index, config=config)
    output = retriever.search(args.query)
    for rank, chunk in enumerate(output["results"], 1):
        print(f"{rank}. {chunk['metadata']['source']} [{chunk['metadata']['locator']}]\n   {chunk['text'][:500]}\n")
    print(f"{output['latency_ms']:.2f} ms | reranker: {output['reranker_backend']}")


if __name__ == "__main__":
    main()
