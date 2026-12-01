# RAGAS before/after report

The requested RAGAS metrics are faithfulness, answer relevancy, context precision, and context recall. The baseline is vector-only retrieval; the candidate final configuration is hybrid vector + BM25 with RRF. Both use top 5 and the same extractive answerer.

| RAGAS metric | Before: vector only | After: hybrid + RRF | Target / status |
|---|---:|---:|---|
| Faithfulness | N/A | N/A | > 0.85; not verified |
| Answer relevancy | N/A | N/A | Not scored |
| Context precision | N/A | N/A | Not scored |
| Context recall | N/A | N/A | Not scored |

An earlier evaluator call returned HTTP 401. After a new key was provisioned and the user approved the data transfer, the provider returned `RateLimitError`; a paced retry with bounded backoff also hit rate limits. No RAGAS values are reported as zero or inferred from lexical checks. See [experiment_log.md](experiment_log.md) for local results and [README](../README.md) for the runner setup.
