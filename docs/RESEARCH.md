# Research and extension plan

## Hypotheses

1. Adversarial evidence roles increase citation recall over a single-agent pipeline.
2. Temperature scaling plus abstention reduces calibration error under corpus shift.
3. Explicit evidence graphs make failure analysis more actionable than free-form transcripts.

## Recommended datasets

- **FEVER** for general-domain fact verification.
- **SciFact** for scientific claims and rationale annotations.
- **Climate-FEVER** for contested climate claims.

Convert each claim/evidence pair to the demo JSONL fields: `doc_id`, `title`, `text`, `claim`, and `label`. Split by claim—not passage—to prevent leakage.

## Strong thesis-style experiment

Compare three matched-budget systems:

| System | Retrieval | Debate | Calibration |
| --- | --- | --- | --- |
| Retrieval-only | Yes | No | No |
| Single agent | Yes | No | Yes |
| VeriGraph | Yes | Advocate + skeptic | Yes |

Report macro-F1, evidence precision/recall, Expected Calibration Error, Brier score, risk-coverage curves, latency, and token/compute cost. Bootstrap confidence intervals over claims and use paired permutation tests for model comparisons.

## High-value extensions

1. Replace hashed features with a pretrained DeBERTa encoder while retaining the same `EvidenceReranker` interface.
2. Add a learned policy that chooses whether to retrieve, debate again, or abstain (contextual bandit or PPO).
3. Add temporal and source-reliability edges to `EvidenceGraph`.
4. Implement counterfactual evaluation by removing the highest-ranked citation.
5. Add an LLM adapter only for claim decomposition and rationale generation; keep verdict scoring grounded in inspected evidence.

## Ablations

- remove skeptic;
- remove neural reranking;
- shuffle source metadata;
- vary top-k and debate rounds;
- disable calibration or abstention;
- test contradictory, stale, and irrelevant evidence stress sets.

## Portfolio demo narrative

Start with a plausible claim, inspect the advocate and skeptic traces, show the evidence graph, then contrast the calibrated abstention with a confident single-agent error. End with the quantitative evaluation table and an error-analysis example.

