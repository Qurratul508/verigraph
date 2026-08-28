from __future__ import annotations

from pathlib import Path

import torch

from .agents import ADVOCATE, SKEPTIC, decompose_claim
from .graph import EvidenceGraph
from .judge import CalibratedJudge
from .model import EvidenceReranker
from .retrieval import HybridRetriever
from .types import Verdict

ROOT = Path(__file__).resolve().parents[2]


class VeriGraph:
    def __init__(self, corpus: str | Path | None = None, checkpoint: str | Path | None = None):
        self.model = EvidenceReranker()
        if checkpoint:
            self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.eval()
        self.retriever = HybridRetriever.from_jsonl(corpus or ROOT / "data/demo.jsonl", self.model)
        self.judge = CalibratedJudge()

    def investigate(self, claim: str, top_k: int = 5) -> Verdict:
        graph = EvidenceGraph()
        subclaims = decompose_claim(claim)
        for subclaim in subclaims:
            evidence = self.retriever.search(subclaim, top_k)
            graph.add(ADVOCATE.argue(subclaim, evidence))
            graph.add(SKEPTIC.argue(subclaim, evidence))
        verdict = self.judge.decide(claim, graph)
        verdict.metadata.update(
            {"subclaims": subclaims, "contested_citations": graph.contested_citations, "top_k": top_k}
        )
        return verdict

