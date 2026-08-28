from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Label(str, Enum):
    SUPPORTS = "supports"
    REFUTES = "refutes"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str = "local"
    published_at: str | None = None


@dataclass(frozen=True)
class Evidence:
    document: Document
    score: float
    stance: Label = Label.INSUFFICIENT
    rationale: str = ""


@dataclass
class AgentMessage:
    agent: str
    position: Label
    rationale: str
    citations: list[str]
    confidence: float


@dataclass
class Verdict:
    claim: str
    label: Label
    confidence: float
    rationale: str
    citations: list[str]
    trace: list[AgentMessage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

