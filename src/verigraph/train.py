from __future__ import annotations

import json
from pathlib import Path

import torch

from .model import EvidenceReranker


def train(data: str | Path, output: str | Path, epochs: int = 20, seed: int = 7) -> list[float]:
    torch.manual_seed(seed)
    rows = [json.loads(line) for line in Path(data).read_text().splitlines() if line.strip()]
    positives = [r for r in rows if r.get("claim") and r.get("label") in {"supports", "refutes"}]
    if len(positives) < 2:
        raise ValueError("Training requires at least two labeled claim/document rows")
    model = EvidenceReranker()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    losses = []
    for _ in range(epochs):
        epoch_loss = 0.0
        for index, row in enumerate(positives):
            negative = positives[(index + 1) % len(positives)]["text"]
            loss = model.pairwise_loss([row["claim"]], [row["text"]], [negative])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach())
        losses.append(epoch_loss / len(positives))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    return losses
