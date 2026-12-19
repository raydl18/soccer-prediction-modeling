"""Score H/D/A probability forecasts against actual results.

Every model in this project outputs an (n, 3) array of probabilities, one row per
match, columns in the order H, D, A, so each row sums to 1. y holds the actual
results as 0 (H), 1 (D), 2 (A), as in load.RESULT_INDEX. Lower is better for both
log loss and Brier score.
"""
import numpy as np
import pandas as pd

OUTCOMES = ["H", "D", "A"]
EPS = 1e-15   # stops log(0) = -inf when a model gives a result 0% and it happens


def _check(probs, y) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"probs must have shape (n, 3), got {probs.shape}")
    if len(probs) != len(y):
        raise ValueError(f"{len(probs)} forecasts but {len(y)} results")
    if not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("each row of probs must sum to 1")
    if not np.isin(y, [0, 1, 2]).all():
        raise ValueError("y must contain only 0, 1, 2")
    return probs, y


def log_loss(probs, y) -> float:
    """Average of -ln(probability given to the result that happened).

    Only the probability on the actual result counts, and confident misses are
    punished hard: giving the result 1% costs ln(100) ~ 4.6 for that match.
    """
    probs, y = _check(probs, y)
    p_actual = probs[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(p_actual, EPS, 1))))


def brier(probs, y) -> float:
    """Average squared distance between the forecast and the result as a one-hot vector.

    A home win is (1, 0, 0); a forecast of (0.5, 0.3, 0.2) scores
    0.5^2 + 0.3^2 + 0.2^2 = 0.38. Summed over the 3 outcomes, so it ranges 0 to 2.
    """
    probs, y = _check(probs, y)
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_table(probs, y, outcome, bins: int = 10, equal_count: bool = False) -> pd.DataFrame:
    """For one outcome, group matches by forecast probability and compare
    the average forecast with how often the outcome actually happened.

    A calibrated model has predicted ~ actual in every row: of all the matches it
    gave a 30% chance of a draw, about 30% should be draws.

    outcome: "H", "D", "A" or 0, 1, 2. bins: equal-width bins over [0, 1];
    empty bins are dropped. equal_count: instead split the matches into `bins`
    groups of about the same size, which works better when the forecasts sit in a
    narrow range (draw probabilities are almost all 0.2 to 0.3).
    """
    probs, y = _check(probs, y)
    k = OUTCOMES.index(outcome) if isinstance(outcome, str) else int(outcome)
    p = probs[:, k]
    hit = (y == k).astype(float)

    if equal_count:
        bin_ = pd.qcut(p, bins, duplicates="drop")
    else:
        bin_ = pd.cut(p, np.linspace(0, 1, bins + 1), include_lowest=True)
    table = (pd.DataFrame({"bin": bin_, "p": p, "hit": hit})
             .groupby("bin", observed=True)
             .agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean")))
    table["gap"] = table["actual"] - table["predicted"]
    return table


if __name__ == "__main__":
    # Uniform forecasts: every match gets 1/3 each, so
    # log loss = -ln(1/3) = ln 3, and Brier = (2/3)^2 + (1/3)^2 + (1/3)^2 = 2/3.
    y = np.array([0, 1, 2, 0, 0, 2, 1])
    uniform = np.full((len(y), 3), 1 / 3)
    assert np.isclose(log_loss(uniform, y), np.log(3)), log_loss(uniform, y)
    assert np.isclose(brier(uniform, y), 2 / 3), brier(uniform, y)

    # A perfect forecast scores 0 on both.
    perfect = np.eye(3)[y]
    assert log_loss(perfect, y) < 1e-12 and brier(perfect, y) == 0

    print(f"uniform: log loss {log_loss(uniform, y):.4f} (ln 3 = {np.log(3):.4f}), "
          f"Brier {brier(uniform, y):.4f} (2/3 = {2 / 3:.4f})")
    print("all checks passed")
