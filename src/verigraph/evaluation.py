from __future__ import annotations

import json
from pathlib import Path

from .pipeline import ROOT, VeriGraph
from .types import Label


def evaluate(path: str | Path | None = None) -> dict[str, float]:
    system = VeriGraph(path)
    examples = [
        json.loads(line)
        for line in Path(path or ROOT / "data/demo.jsonl").read_text().splitlines()
        if line.strip()
    ]
    labeled = [row for row in examples if row.get("claim") and row.get("label")]
    correct = 0
    citation_hits = 0
    abstained = 0
    for row in labeled:
        verdict = system.investigate(row["claim"])
        correct += verdict.label.value == row["label"]
        citation_hits += row["doc_id"] in verdict.citations
        abstained += verdict.label == Label.INSUFFICIENT
    n = max(1, len(labeled))
    return {"accuracy": correct / n, "citation_recall": citation_hits / n, "coverage": 1 - abstained / n, "n": n}
