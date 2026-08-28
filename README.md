# VeriGraph 

**A trainable multi-agent system for evidence-grounded claim investigation.**

Status: Research prototype is under active development.
VeriGraph decomposes a complex claim, retrieves a local evidence corpus, reranks passages with a PyTorch cross-encoder, lets advocate and skeptic agents construct competing evidence graphs, and uses a judge to return a calibrated verdict with citations or abstain.

This is designed as a graduate-level NLP/agentic-AI portfolio project: the agent topology is explicit, the neural component is trainable, every verdict is auditable, and the evaluation compares deliberation against retrieval-only and single-agent baselines.

## Research question

> Does structured adversarial deliberation improve citation faithfulness and calibration over a single-agent RAG pipeline?

## Architecture

```mermaid
flowchart TD
    C[Claim] --> D[Claim decomposer]
    D --> R[Hybrid retriever]
    R --> N[PyTorch neural reranker]
    N --> A[Advocate]
    N --> S[Skeptic]
    A --> G[Evidence graph]
    S --> G
    G --> J[Calibrated judge]
    J -->|enough evidence| V[Verdict + citations]
    J -->|uncertain| X[Abstain]
```

## What makes it showcase-worthy

- A real `torch.nn.Module` evidence reranker with pairwise ranking loss.
- Typed agent messages and a bounded state-machine orchestration loop.
- Evidence provenance and a directed support/contradiction graph.
- Confidence calibration and selective prediction (abstention).
- Reproducible experiments with retrieval-only, single-agent, and debate baselines.
- Offline-first demo: no API key is required. Optional LLM adapters can be added later.
- FastAPI service, CLI, tests, Dockerfile, and CI.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
verigraph investigate --claim "The city reached net-zero electricity in 2024."
verigraph evaluate
pytest
```

The included miniature corpus is deliberately contradictory so the full system can be demonstrated immediately.

## Train the reranker

```bash
verigraph train --epochs 20 --output artifacts/reranker.pt
verigraph investigate --checkpoint artifacts/reranker.pt \
  --claim "The city reached net-zero electricity in 2024."
```

For a serious experiment, replace `data/demo.jsonl` with FEVER, SciFact, or Climate-FEVER transformed to the same JSONL schema. See [docs/RESEARCH.md](docs/RESEARCH.md).

## API

```bash
uvicorn verigraph.api:app --reload
curl -X POST http://localhost:8000/investigate \
  -H 'Content-Type: application/json' \
  -d '{"claim":"The city reached net-zero electricity in 2024."}'
```

## Repository map

```text
verigraph/
├── src/verigraph/       # models, agents, retrieval, graph, pipeline
├── data/                # self-contained contradictory demo corpus
├── configs/             # reproducible experiment configuration
├── tests/               # unit and end-to-end tests
├── docs/RESEARCH.md     # research framing and extension roadmap
└── .github/workflows/   # CI
```

## Responsible use

VeriGraph is a research prototype, not a source of legal, medical, or financial truth. Its verdict is constrained by the supplied corpus. The system exposes citations and abstains when evidence is weak, but users must still inspect primary sources.

