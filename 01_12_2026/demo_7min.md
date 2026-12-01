# Seven-minute knowledge assistant demo

## 0:00–0:45 — Problem and corpus

Explain that the assistant searches 52 company-reference files across PDF, Word, and CSV. Show `sources.md` and the ingestion summary: 640 chunks; the second run skipped all 52 unchanged files.

## 0:45–1:45 — Architecture

Show the request path: question → TF-IDF vector retrieval + BM25 → reciprocal-rank fusion → optional cross-encoder → answer with validated inline citations. Point to `hybrid_search.py` and `api.py`. Note the cross-encoder needs its model weights available.

## 1:45–3:00 — Live API

Start the app with `KNOWLEDGE_ASSISTANT_API_KEY` configured and open `/docs`. Call `GET /health`, then submit `POST /ask` with a question about a Finance or People document and the API key. Show the answer, citation, source snippet, and confidence.

## 3:00–4:00 — Citation and error behavior

Use the unit tests to demonstrate rejection of a fabricated citation, the no-results fallback, and clear LLM failure/timeout responses. Explain that every normal answer is tied to returned sources or replaced by a fallback.

## 4:00–5:00 — Retrieval ablation

Show `evaluation/report.md`: four settings all achieved 10/10 Hit@5 on the Task 2 sample. The selected default is hybrid without reranking because it keeps both ranking signals while avoiding additional reranker latency on this sample.

## 5:00–6:15 — Evaluation status

Show `evaluation/golden_20.json` and the experiment log. The local source-hit and citation checks passed 20/20 for vector-only and hybrid. RAGAS is prepared to report faithfulness, answer relevancy, context precision, and context recall, but its evaluator call was rejected with HTTP 401. Do not claim that the 0.85 faithfulness target has been met.

## 6:15–7:00 — Limitations and next action

Explain that the corpus is synthetic and repetitive, so perfect source-hit results do not predict performance on real company documents. The next step is to configure a usable evaluator key, rerun RAGAS, and review any faithfulness misses before presenting a final score.
