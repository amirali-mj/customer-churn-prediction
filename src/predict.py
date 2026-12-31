"""Use the same validated input schema for CLI, single and batch predictions."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import MODEL, validate
from .evaluate import ranking


def score(frame, bundle):
    X = validate(frame)
    scores = bundle["pipeline"].predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "input_row": np.arange(1, len(X) + 1),
            "risk_score": scores,
            "flag": (scores >= bundle["threshold"]).astype(int),
            "rank": ranking(scores).argsort() + 1,
        }
    )


def main():
    parser = argparse.ArgumentParser(description="Score a CSV in input order.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/scores.csv"))
    args = parser.parse_args()
    if not MODEL.exists():
        parser.error("Run python -m src.train first.")
    result = score(pd.read_csv(args.input), joblib.load(MODEL))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
