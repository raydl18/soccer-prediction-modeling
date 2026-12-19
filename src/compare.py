"""Step 5: is the gap between Poisson and the market real, or luck?

The test set is only 129 matches, and each result is partly luck. A paired
bootstrap measures how much the log-loss gap would move if a different set of
matches had been played: draw 129 matches at random with replacement, score
both models on the same draw, record the difference, and repeat. If the range
of differences comfortably includes 0, the test set can't tell the models apart.
"""
import numpy as np

from baseline import TEST_SEASON, market, split
from load import load_all
from poisson import expected_goals, fit, outcome_probs, rate_promoted, team_index

N_BOOT = 10_000
SEED = 0   # fixed so the report's numbers come out the same every run


def per_match_log_loss(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-ln(probability given to the actual result), one value per match."""
    return -np.log(probs[np.arange(len(y)), y])


def paired_bootstrap(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Mean of diff over n_boot resamples of the matches.

    Paired: each resample uses the same matches for both models, because some
    matches are hard for everyone and that shouldn't count as a model difference.
    """
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    return diff[picks].mean(axis=1)


if __name__ == "__main__":
    df = load_all()
    train, test = split(df)
    y = test["y"].to_numpy()

    idx = team_index(df)
    model = fit(train, idx)
    rate_promoted(model, idx, df, TEST_SEASON)
    p_poisson = outcome_probs(*expected_goals(model, idx, test))
    p_market = market(test)

    # negative = Poisson better on that match
    diff = per_match_log_loss(p_poisson, y) - per_match_log_loss(p_market, y)
    boot = paired_bootstrap(diff)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print(f"test matches: {len(y)}")
    print(f"log loss gap (Poisson - market): {diff.mean():+.4f}")
    print(f"95% bootstrap interval:          {lo:+.4f} to {hi:+.4f}")
    print(f"resamples where Poisson wins:    {(boot < 0).mean():.0%}")
    print(f"matches where Poisson gave the actual result more probability: {(diff < 0).mean():.0%}")
