from __future__ import annotations

from dataclasses import dataclass, field

from .types import AgentMessage


@dataclass
class EvidenceGraph:
    """Bipartite claim↔evidence graph represented without external dependencies."""

    messages: list[AgentMessage] = field(default_factory=list)
    citation_to_agents: dict[str, set[str]] = field(default_factory=dict)

    def add(self, message: AgentMessage) -> None:
        self.messages.append(message)
        for citation in message.citations:
            self.citation_to_agents.setdefault(citation, set()).add(message.agent)

    @property
    def contested_citations(self) -> list[str]:
        return [citation for citation, agents in self.citation_to_agents.items() if len(agents) > 1]

