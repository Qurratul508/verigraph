from __future__ import annotations

import math

from .graph import EvidenceGraph
from .types import Label, Verdict


class CalibratedJudge:
    def __init__(self, abstain_threshold: float = 0.58, temperature: float = 1.25):
        self.abstain_threshold = abstain_threshold
        self.temperature = temperature

    def decide(self, claim: str, graph: EvidenceGraph) -> Verdict:
        support = sum(m.confidence for m in graph.messages if m.position == Label.SUPPORTS)
        refute = sum(m.confidence for m in graph.messages if m.position == Label.REFUTES)
        probability = 1 / (1 + math.exp(-(support - refute) / self.temperature))
        confidence = max(probability, 1 - probability)
        if confidence < self.abstain_threshold or not graph.messages:
            label = Label.INSUFFICIENT
            rationale = "Evidence is conflicting or too weak; the system abstains."
        elif probability >= 0.5:
            label = Label.SUPPORTS
            rationale = "The weighted evidence graph favors support."
        else:
            label = Label.REFUTES
            rationale = "The weighted evidence graph favors refutation."
        citations = sorted({c for message in graph.messages for c in message.citations})
        return Verdict(claim, label, confidence, rationale, citations, graph.messages)

