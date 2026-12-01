# Evaluation experiment log

The golden set is [golden_20.json](golden_20.json), with one expected source per question. The corpus itself is synthetic and repetitive; see the limitations in the project README.

| Run | Retrieval config | Questions | Source Hit@5 | Citation validation | Mean retrieval latency | RAGAS status |
|---|---|---:|---:|---:|---:|---|
| Baseline | TF-IDF vector only, top 5 | 20 | 20/20 (100%) | 20/20 (100%) | 4.76 ms/query (latest local run) | Not scored |
| Candidate final | TF-IDF + BM25 with RRF, top 5 | 20 | 20/20 (100%) | 20/20 (100%) | 9.53 ms/query (latest local run) | Not scored |

## RAGAS attempt

An earlier RAGAS 0.3.9 attempt for faithfulness, answer relevancy, context precision, and context recall using `gpt-4o-mini` and `text-embedding-3-small` returned HTTP 401. A new evaluator key was provisioned in the ignored local `.env.local` file with mode 0600. After the user approved data transfer to OpenAI, the run reached the provider but returned `RateLimitError` on all attempts. A follow-up with sequential pacing and bounded backoff also hit rate limits. No metric scores were produced; RAGAS values remain **N/A**, not zero.

## Analysis and decision

Both retrieval configs found the expected source in the top five for every synthetic question, and the API citation validator accepted every extractive answer. There was no retrieval or citation failure to fix against this dataset. Local latency varied between runs, so it is not used as a decision signal. Hybrid retrieval remains selected to retain the independent BM25 signal; its effect on RAGAS metrics cannot be compared until provider rate limits permit the evaluation. These checks do not establish semantic faithfulness; the requested 0.85 RAGAS target remains unverified. The next action is to check the selected project’s model rate limits and retry when request capacity is available.

The reproducible local checks are in [offline_checks.json](offline_checks.json), produced by `python3 evaluation/run_offline_checks.py`. The RAGAS runner writes detailed per-question metrics to [ragas_results.json](ragas_results.json) when successful. Its failed run was not treated as an evaluation score.
