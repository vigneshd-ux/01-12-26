# Hybrid retrieval ablation

Measured against 10 fixed questions with expected source documents. Hit@5 counts a query as a hit when the expected source appears in its five returned chunks. Latency is the mean per-query time after one warmup query, on the local 640-chunk index.

| Configuration | Hit@5 | Latency (ms/query) |
|---|---:|---:|
| Vector only | 10/10 (100%) | 0.98 |
| Hybrid (vector + BM25 with RRF) | 10/10 (100%) | 2.03 |
| Vector + reranker | 10/10 (100%) | 3.46 |
| Hybrid + reranker | 10/10 (100%) | 4.61 |

**Default:** hybrid retrieval, with reranking disabled. All four settings tied on Hit@5; hybrid adds the BM25 ranking signal for 1.05 ms/query over vector-only in this run. Reranking did not improve measured Hit@5.

**Reranker measurement note:** this environment could not resolve `huggingface.co`, so the two reranker-on rows use the included offline token-interaction pair scorer. The configured Sentence Transformers CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is implemented and will rerank the top 50 candidates to top 5 when the model is available, but these numbers are not a model-based CrossEncoder evaluation.

The benchmark questions and expected sources are in [`questions.json`](questions.json); configurations are in [`configs.json`](configs.json), and the raw results are in [`results.json`](results.json).
