# YOHO company knowledge corpus and indexing

This project builds a local, incremental document index over 52 fictional company reference documents: 24 PDFs, 16 Word files, and 12 CSV files. The corpus is synthetic and generated for this exercise; see [sources.md](sources.md) for file-by-file notes.

## Setup

```sh
python3 -m pip install -r requirements.txt
```

To recreate the corpus and its source catalog:

```sh
python3 generate_corpus.py
```

## Ingest

```sh
python3 ingest.py
```

The default index is written to `index/chunks.jsonl`, with incremental state in `index/ingestion_state.json`. Each chunk has a stable SHA-256 ID based on its relative source path and page, section, or CSV row locator. Every indexed chunk also carries its source file's SHA-256 hash and extraction metadata. CSV rows are converted into labeled `column: value` text and indexed one row per chunk, retaining the row locator.

Narrative documents are split into 128-token chunks within their page or paragraph units. A file is re-indexed only when its SHA-256 hash changes. To run with a different data folder or chunk size, pass `--data`, `--output`, `--state`, and `--chunk-size` options.

The verified two-run output is recorded in [ingestion_runs.txt](ingestion_runs.txt): the first run indexed 52 files into 640 chunks, and the second run skipped all 52 unchanged files with zero re-indexing. The index contains 640 unique IDs, 52 file hashes, and 156 CSV row chunks.

## Hybrid search and reranking

`hybrid_search.py` provides TF-IDF vector cosine retrieval, BM25 retrieval, and reciprocal-rank fusion (RRF). The `SearchConfig` options `use_bm25`, `use_reranker`, `top_k`, and `candidate_k` can be set in [config/search_config.json](config/search_config.json), through environment variables, or via `load_config()` overrides. Environment values override the JSON file. Optional query rewriting expands a small set of terms and is disabled by default.

When enabled, reranking scores the top `candidate_k` results (50 by default) and returns `top_k` (5 by default). The production adapter uses the trained `cross-encoder/ms-marco-MiniLM-L-6-v2` model through Sentence Transformers. The first use needs the model weights available locally or network access to Hugging Face. Run a search with the reranker enabled using `USE_RERANKER=true python3 search.py "your question"`.

Run the 10-question ablation and the unit tests with:

```sh
python3 benchmark.py
python3 -m unittest discover -s tests -p 'test_hybrid_search.py' -v
```

The four-configuration table and exact run measurements are in [evaluation/report.md](evaluation/report.md) and [evaluation/results.json](evaluation/results.json). This environment could not reach Hugging Face to fetch the trained reranker weights, so the ablation uses an offline token-interaction pair scorer for the two reranker-on rows; the actual CrossEncoder adapter is implemented but its model-based latency and relevance have not been measured here. The ten fixed queries all hit their expected source within five chunks. With hit rate tied, the selected default is hybrid retrieval without reranking: BM25 adds a lexical ranking signal at about 2.03 ms/query in the local benchmark, while the offline reranker did not improve Hit@5.

## Citation API

`api.py` exposes `GET /health` and an API-key-protected `POST /ask`. The default answerer is extractive and runs locally; production LLM integrations can implement the `Answerer` protocol. Citation validation strips unsupported inline references and replaces uncited generations with a cited fallback. When no source is found, the API returns a clear fallback answer with an empty `sources` list. LLM failures return 502 and timeouts return 504, each with a cited fallback when a source was retrieved. The app also provides an interactive Swagger demo at `/docs` and a landing page at `/`.

Start the API after setting a local key:

```sh
KNOWLEDGE_ASSISTANT_API_KEY='replace-with-a-long-random-secret' uvicorn api:app --host 127.0.0.1 --port 8000
```

Example request:

```sh
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: replace-with-a-long-random-secret' \
  -d '{"question":"What does the finance standard say about approvals?"}'
```

Run the six API tests with mocked answerers plus the RRF/config unit tests:

```sh
python3 -m unittest discover -s tests -v
```

## Architecture, evaluation, and limitations

The local path is: PDF/DOCX/CSV extraction → stable, hash-tracked chunks → TF-IDF vector and optional BM25 retrieval → RRF → optional cross-encoder reranking → answerer → inline citation validation → FastAPI response. The default answerer is extractive; a production LLM can be injected through the `Answerer` interface. The built-in 52-file corpus is synthetic and is intended to exercise the ingestion path, not to represent real enterprise policy material.

The 20-question golden set is [evaluation/golden_20.json](evaluation/golden_20.json). The RAGAS runner scores faithfulness, answer relevancy, context precision, and context recall for a vector-only baseline and the selected hybrid configuration. Install the optional evaluation dependencies and run it with a valid OpenAI evaluator key:

```sh
python3 -m pip install -r requirements-evaluation.txt
export OPENAI_API_KEY='your-valid-key'
python3 evaluation/run_ragas.py
```

Current local checks found the expected source in the top five and validated a citation for all 20 questions under both vector-only and hybrid retrieval. These are retrieval/citation checks, not RAGAS scores. **RAGAS results are pending**: an earlier evaluator key returned HTTP 401; after a new key was provisioned and data transfer approved, the provider rate limited both the initial run and a paced retry. No faithfulness score has been recorded and the 0.85 target is unverified. The [before/after RAGAS table](evaluation/ragas_report.md) keeps those metrics as N/A rather than substituting a proxy. See the [experiment log](evaluation/experiment_log.md), [RAGAS result status](evaluation/ragas_results.json), [client summary](client_summary.md), and [seven-minute demo guide](demo_7min.md).

Limitations: generated corpus content is repetitive; the 20 golden references are derived from that corpus; local Hit@5 can therefore overstate real-world retrieval performance. No model-based RAGAS score is available until provider rate limits permit the evaluation. The actual neural reranker also needs local model weights or network access on first use. Human review on representative company documents remains necessary before relying on results.
