# Client summary: what faithfulness tells us

## Can we trust an answer to stay within the documents?

Faithfulness measures how much of an answer can be supported by the passages the assistant retrieved. A score of **1.00** means the evaluator found support for every claim it checked. A score of **0.85** means roughly 85 out of 100 checked claims were supported; the remainder need investigation. It does not measure whether the source documents are correct, complete, or up to date.

## Current status

The team prepared a 20-question evaluation set and locally checked retrieval and citations. The expected source appeared in the top five for all 20 questions, and all 20 extractive answers passed citation validation. These are useful workflow checks, but they are not a RAGAS faithfulness score.

An earlier RAGAS evaluator attempt could not authenticate. A new key was provisioned, and permission to send the evaluation data to OpenAI was granted. The provider rate limited the run and a paced retry, so no faithfulness score is available yet; the 0.85 target remains open until the project has enough request capacity and a run completes.

## What the score will help us decide

- If claims are unsupported, inspect the answer and retrieved passages for each miss.
- Improve retrieval or answer grounding, then rerun the same questions for a fair comparison.
- Use the score as one quality signal alongside citation checks and human review.

**Business takeaway:** cited answers make it easier to trace information, but citations alone do not prove every statement is supported. Faithfulness testing checks that link systematically.
