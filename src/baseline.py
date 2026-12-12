"""Step 3: the floor and the ceiling every real model sits between.

Train on 2024-25 and 2025-26, test on 2026-27. Three forecasts:
- uniform: 1/3 each, knows nothing (the floor)
- base rates: how often H, D, A happened in the training seasons, same for every match
- market: closing-odds probabilities (the ceiling to beat)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import brier, log_loss
from load import MARKET_COLS, load_all

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

TRAIN_SEASONS = ["2024-25", "2025-26"]
TEST_SEASON = "2026-27"


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["season"].isin(TRAIN_SEASONS)]
    test = df[df["season"] == TEST_SEASON]
    return train, test


def uniform(n: int) -> np.ndarray:
    return np.full((n, 3), 1 / 3)


def base_rates(train: pd.DataFrame, n: int) -> np.ndarray:
    """Share of H, D, A in the training matches, repeated for n matches.
    Computed from training data only, so the test results can't leak in."""
    rates = np.bincount(train["y"], minlength=3) / len(train)
    return np.tile(rates, (n, 1))


def market(test: pd.DataFrame) -> np.ndarray:
    return test[MARKET_COLS].to_numpy()


def score(name: str, probs: np.ndarray, y: np.ndarray) -> dict:
    return {"model": name, "log_loss": log_loss(probs, y), "brier": brier(probs, y), "n": len(y)}


if __name__ == "__main__":
    train, test = split(load_all())
    y = test["y"].to_numpy()

    results = pd.DataFrame([
        score("uniform", uniform(len(test)), y),
        score("base rates", base_rates(train, len(test)), y),
        score("market", market(test), y),
    ])

    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "baseline.csv", index=False)

    rates = base_rates(train, 1)[0]
    print(f"train: {len(train)} matches, test: {len(test)} matches")
    print(f"training base rates: H {rates[0]:.3f}, D {rates[1]:.3f}, A {rates[2]:.3f}\n")
    print(results.to_string(index=False, float_format="%.4f"))
    print(f"\nSaved to {RESULTS / 'baseline.csv'}")
