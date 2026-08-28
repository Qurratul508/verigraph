import torch

from verigraph.model import EvidenceReranker


def test_model_shape_and_gradient():
    model = EvidenceReranker(dimension=64, hidden=16)
    scores = model(["a claim", "another claim"], ["some evidence", "other evidence"])
    assert scores.shape == (2,)
    loss = scores.sum()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_pairwise_loss_is_finite():
    model = EvidenceReranker(dimension=64, hidden=16)
    loss = model.pairwise_loss(["claim"], ["relevant claim evidence"], ["unrelated passage"])
    assert torch.isfinite(loss)

