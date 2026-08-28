from verigraph.agents import decompose_claim
from verigraph.graph import EvidenceGraph
from verigraph.judge import CalibratedJudge
from verigraph.pipeline import VeriGraph
from verigraph.types import AgentMessage, Label


def test_decomposition():
    assert len(decompose_claim("The grid was clean and prices fell")) == 2


def test_judge_abstains_on_balanced_arguments():
    graph = EvidenceGraph()
    graph.add(AgentMessage("a", Label.SUPPORTS, "", ["1"], 0.8))
    graph.add(AgentMessage("b", Label.REFUTES, "", ["2"], 0.8))
    assert CalibratedJudge().decide("a sufficiently long claim", graph).label == Label.INSUFFICIENT


def test_end_to_end_has_trace_and_citations():
    result = VeriGraph().investigate("The city reached net-zero electricity in 2024.")
    assert result.trace
    assert "energy-report-2024" in result.citations
    assert 0.5 <= result.confidence <= 1.0

