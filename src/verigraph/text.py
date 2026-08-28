from __future__ import annotations

import hashlib
import re
from collections import Counter

import torch

TOKEN_RE = re.compile(r"[a-z0-9]+")
NEGATIONS = {"not", "never", "no", "false", "failed", "denied", "without"}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def hashed_bow(text: str, dimension: int = 2048) -> torch.Tensor:
    """Stable signed feature hashing without a learned tokenizer dependency."""
    vector = torch.zeros(dimension, dtype=torch.float32)
    counts = Counter(tokenize(text))
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        index = int.from_bytes(digest, "little") % dimension
        sign = 1.0 if digest[0] % 2 == 0 else -1.0
        vector[index] += sign * (1.0 + count) ** 0.5
    return vector / vector.norm().clamp_min(1e-8)


def lexical_overlap(left: str, right: str) -> float:
    a, b = set(tokenize(left)), set(tokenize(right))
    return len(a & b) / max(1, len(a | b))


def has_negation(text: str) -> bool:
    return bool(set(tokenize(text)) & NEGATIONS)

