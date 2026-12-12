"""Step 4: Poisson goals model (Maher, 1982).

Each team gets an attack rating and a defense rating. Goals in a match are
Poisson with mean

    home goals:  base * home * attack[home team] * defense[away team]
    away goals:  base *        attack[away team] * defense[home team]

attack > 1: scores more than average. defense > 1: concedes more than average
(so lower defense is better). home: how much more a team scores at home.
base: average goals per team per match when two average teams meet away from home.

Fit on the training seasons with Maher's iterative update, then turn each test
match's two expected goal counts into H/D/A probabilities via the scoreline grid.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from baseline import RESULTS, TEST_SEASON, TRAIN_SEASONS, score, split
from load import load_all

MAX_GOALS = 10   # scoreline grid runs 0-0 to 10-10; P(a team scores 11+) is negligible


def team_index(df: pd.DataFrame) -> dict[str, int]:
    """Every team that appears anywhere in df, mapped to 0, 1, 2, ... in alphabetical order."""
    teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    return {t: i for i, t in enumerate(teams)}


def fit(matches: pd.DataFrame, idx: dict[str, int], tol: float = 1e-10, max_iter: int = 1000) -> dict:
    """Maher's update: each round, set every rating to the value that makes the
    team's expected goals equal its actual goals, holding the others fixed.

    attack[i]  = goals i scored   / goals i would score   with attack 1
    defense[i] = goals i conceded / goals i would concede with defense 1

    then recenter so attack and defense each average 1 over the teams that played,
    and refit home and base. Repeat until nothing changes. The fixed point is the
    maximum-likelihood fit.
    """
    n = len(idx)
    h = matches["HomeTeam"].map(idx).to_numpy()
    a = matches["AwayTeam"].map(idx).to_numpy()
    hg = matches["FTHG"].to_numpy(dtype=float)
    ag = matches["FTAG"].to_numpy(dtype=float)

    def per_team(at_home, away, values_home, values_away):
        """Sum values over each team's home matches plus its away matches."""
        return np.bincount(at_home, values_home, n) + np.bincount(away, values_away, n)

    scored = per_team(h, a, hg, ag)
    conceded = per_team(h, a, ag, hg)
    played = np.bincount(h, minlength=n) + np.bincount(a, minlength=n) > 0

    attack, defense = np.ones(n), np.ones(n)
    home, base = 1.0, (hg.sum() + ag.sum()) / (2 * len(matches))

    for it in range(1, max_iter + 1):
        old = np.concatenate([attack, defense, [home, base]])

        # expected goals for each team if its own attack were 1
        attack[played] = scored[played] / per_team(h, a, base * home * defense[a], base * defense[h])[played]
        # expected goals against each team if its own defense were 1
        defense[played] = conceded[played] / per_team(h, a, base * attack[a], base * home * attack[h])[played]

        # recenter: only attack x defense x base is identified, so pin the averages at 1
        attack[played] /= attack[played].mean()
        defense[played] /= defense[played].mean()

        home = hg.sum() / (base * attack[h] * defense[a]).sum()
        base = (hg.sum() + ag.sum()) / (home * attack[h] * defense[a] + attack[a] * defense[h]).sum()

        if np.abs(np.concatenate([attack, defense, [home, base]]) - old).max() < tol:
            break
    else:
        raise RuntimeError(f"did not converge in {max_iter} rounds")

    attack[~played] = np.nan
    defense[~played] = np.nan
    return {"attack": attack, "defense": defense, "home": home, "base": base, "rounds": it}


def promoted(df: pd.DataFrame, season: str) -> set[str]:
    """Teams in `season` that weren't in the season before."""
    seasons = sorted(df["season"].unique())
    prev = seasons[seasons.index(season) - 1]
    return set(df.loc[df.season == season, "HomeTeam"]) - set(df.loc[df.season == prev, "HomeTeam"])


def rate_promoted(model: dict, idx: dict[str, int], df: pd.DataFrame, season: str) -> list[str]:
    """Give the teams promoted into `season` the average rating of the teams
    promoted the year before. Their own old ratings (if any, e.g. Ipswich from
    2024-25) are from a relegation season and the squad has changed since."""
    seasons = sorted(df["season"].unique())
    last_year = [idx[t] for t in promoted(df, seasons[seasons.index(season) - 1])]
    new = sorted(promoted(df, season))
    for t in new:
        model["attack"][idx[t]] = model["attack"][last_year].mean()
        model["defense"][idx[t]] = model["defense"][last_year].mean()
    return new


def expected_goals(model: dict, idx: dict[str, int], matches: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = matches["HomeTeam"].map(idx).to_numpy()
    a = matches["AwayTeam"].map(idx).to_numpy()
    lam_home = model["base"] * model["home"] * model["attack"][h] * model["defense"][a]
    lam_away = model["base"] * model["attack"][a] * model["defense"][h]
    return lam_home, lam_away


def outcome_probs(lam_home: np.ndarray, lam_away: np.ndarray) -> np.ndarray:
    """P(H), P(D), P(A) from the scoreline grid.

    The two goal counts are independent Poissons, so P(home i, away j) =
    P(home scores i) * P(away scores j). Home win = sum below the diagonal
    (i > j), draw = the diagonal, away win = above it.
    """
    goals = np.arange(MAX_GOALS + 1)
    p_home = poisson.pmf(goals[None, :], lam_home[:, None])   # (n matches, 11)
    p_away = poisson.pmf(goals[None, :], lam_away[:, None])
    grid = p_home[:, :, None] * p_away[:, None, :]            # (n, 11 home goals, 11 away goals)

    probs = np.stack([
        np.tril(grid, k=-1).sum(axis=(1, 2)),             # i > j
        np.trace(grid, axis1=1, axis2=2),                 # i == j
        np.triu(grid, k=1).sum(axis=(1, 2)),              # i < j
    ], axis=1)
    return probs / probs.sum(axis=1, keepdims=True)       # spread the tiny 11+ goal mass back in


def ratings_table(model: dict, idx: dict[str, int], teams: list[str]) -> pd.DataFrame:
    """attack / defense: goals scored per goal conceded against an average side.
    Higher strength = better team."""
    rows = [(t, model["attack"][idx[t]], model["defense"][idx[t]]) for t in teams]
    table = pd.DataFrame(rows, columns=["team", "attack", "defense"]).set_index("team")
    table["strength"] = table["attack"] / table["defense"]
    return table.sort_values("strength", ascending=False)


if __name__ == "__main__":
    df = load_all()
    train, test = split(df)
    idx = team_index(df)

    model = fit(train, idx)
    new = rate_promoted(model, idx, df, TEST_SEASON)
    probs = outcome_probs(*expected_goals(model, idx, test))

    result = pd.DataFrame([score("poisson", probs, test["y"].to_numpy())])
    RESULTS.mkdir(exist_ok=True)
    result.to_csv(RESULTS / "poisson.csv", index=False)

    test_teams = sorted(set(test["HomeTeam"]))
    table = ratings_table(model, idx, test_teams)
    table.to_csv(RESULTS / "poisson_ratings.csv")

    print(f"fit on {', '.join(TRAIN_SEASONS)} ({len(train)} matches), converged in {model['rounds']} rounds")
    print(f"home advantage {model['home']:.3f}, base {model['base']:.3f} goals")
    print(f"promoted into {TEST_SEASON}, given last year's promoted average: {', '.join(new)}\n")
    print(f"ratings of the {TEST_SEASON} teams:")
    print(table.to_string(float_format="%.3f"))
    print()
    print(pd.concat([pd.read_csv(RESULTS / "baseline.csv"), result])
          .sort_values("log_loss", ascending=False).to_string(index=False, float_format="%.4f"))
    print(f"\nSaved to {RESULTS / 'poisson.csv'} and {RESULTS / 'poisson_ratings.csv'}")
