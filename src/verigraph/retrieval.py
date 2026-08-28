from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import torch

from .model import EvidenceReranker
from .text import tokenize
from .types import Document, Evidence


class HybridRetriever:
    def __init__(self, documents: list[Document], reranker: EvidenceReranker | None = None):
        self.documents = documents
        self.reranker = reranker
        self.doc_tokens = [Counter(tokenize(d.title + " " + d.text)) for d in documents]
        self.df = Counter(t for bag in self.doc_tokens for t in bag)

    @classmethod
    def from_jsonl(cls, path: str | Path, reranker: EvidenceReranker | None = None):
        docs = []
        with Path(path).open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "text" in row:
                    docs.append(Document(**{k: row[k] for k in Document.__dataclass_fields__ if k in row}))
        return cls(docs, reranker)

    def _bm25(self, query: str, index: int) -> float:
        terms, bag = tokenize(query), self.doc_tokens[index]
        n = len(self.documents)
        score = 0.0
        for term in terms:
            tf = bag[term]
            if tf:
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += idf * tf / (tf + 1.2)
        return score

    @torch.inference_mode()
    def search(self, query: str, k: int = 5) -> list[Evidence]:
        lexical = torch.tensor([self._bm25(query, i) for i in range(len(self.documents))])
        if self.reranker is not None:
            neural = self.reranker([query] * len(self.documents), [d.text for d in self.documents])
            neural = torch.sigmoid(neural)
            scores = 0.65 * lexical / lexical.max().clamp_min(1e-8) + 0.35 * neural
        else:
            scores = lexical
        indices = torch.topk(scores, min(k, len(self.documents))).indices.tolist()
        return [Evidence(self.documents[i], float(scores[i])) for i in indices]
