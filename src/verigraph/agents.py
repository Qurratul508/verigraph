from __future__ import annotations

import re
from dataclasses import dataclass

from .text import has_negation, lexical_overlap
from .types import AgentMessage, Evidence, Label


def decompose_claim(claim: str) -> list[str]:
    """Conservative atomic-claim decomposition, swappable for an LLM adapter."""
    parts = re.split(r"\b(?:and|but|while|although)\b|[;]", claim, flags=re.I)
    return [p.strip(" .") for p in parts if len(p.strip().split()) >= 2] or [claim]


@dataclass
class EvidenceAgent:
    name: str
    target: Label

    def argue(self, claim: str, evidence: list[Evidence]) -> AgentMessage:
        candidates: list[tuple[float, Evidence]] = []
        claim_negative = has_negation(claim)
        for item in evidence:
            overlap = lexical_overlap(claim, item.document.text)
            contradiction = claim_negative != has_negation(item.document.text)
            aligned = (self.target == Label.REFUTES and contradiction) or (
                self.target == Label.SUPPORTS and not contradiction
            )
            candidates.append((item.score * overlap * (1.25 if aligned else 0.35), item))
        candidates.sort(key=lambda row: row[0], reverse=True)
        chosen = [item for score, item in candidates[:2] if score > 0]
        confidence = min(0.95, sum(score for score, _ in candidates[:2]) / max(1, len(chosen)))
        citations = [item.document.doc_id for item in chosen]
        rationale = (
            f"{self.name} found {len(chosen)} passages consistent with a {self.target.value} case: "
            + "; ".join(item.document.title for item in chosen)
        )
        return AgentMessage(self.name, self.target, rationale, citations, confidence)


ADVOCATE = EvidenceAgent("advocate", Label.SUPPORTS)
SKEPTIC = EvidenceAgent("skeptic", Label.REFUTES)

