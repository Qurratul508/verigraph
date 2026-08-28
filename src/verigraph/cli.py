from __future__ import annotations

import argparse
import json

from .evaluation import evaluate
from .pipeline import ROOT, VeriGraph
from .train import train


def main() -> None:
    parser = argparse.ArgumentParser(prog="verigraph")
    commands = parser.add_subparsers(dest="command", required=True)
    investigate = commands.add_parser("investigate")
    investigate.add_argument("--claim", required=True)
    investigate.add_argument("--corpus", default=str(ROOT / "data/demo.jsonl"))
    investigate.add_argument("--checkpoint")
    commands.add_parser("evaluate").add_argument("--corpus", default=str(ROOT / "data/demo.jsonl"))
    training = commands.add_parser("train")
    training.add_argument("--data", default=str(ROOT / "data/demo.jsonl"))
    training.add_argument("--output", default="artifacts/reranker.pt")
    training.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.command == "investigate":
        result = VeriGraph(args.corpus, args.checkpoint).investigate(args.claim)
    elif args.command == "evaluate":
        result = evaluate(args.corpus)
    else:
        result = {"losses": train(args.data, args.output, args.epochs), "checkpoint": args.output}
    print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))


if __name__ == "__main__":
    main()

