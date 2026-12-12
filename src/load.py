"""Load and combine football-data.co.uk Premier League seasons into one table."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

SEASONS = {
    "2024-25": "EPL 24-25.csv",
    "2025-26": "EPL 25-26.csv",
    "2026-27": "EPL 26-27.csv",
}

KEEP = ["Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "AvgCH", "AvgCD", "AvgCA"]   # C = closing odds, averaged across bookmakers
# xG(expected goals) only present from 2026-27 on, so not using it for the data
RESULT_INDEX = {"H": 0, "D": 1, "A": 2}
MARKET_COLS = ["mkt_H", "mkt_D", "mkt_A"]


def load_season(season: str, filename: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / filename, encoding="latin1")
    cols = KEEP
    df = df[cols].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["season"] = season
    return df


def add_market_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Odds o imply probability 1/o. The three sum to slightly over 1
    (the bookmaker margin), so divide by the sum to normalize."""
    inv = 1 / df[["AvgCH", "AvgCD", "AvgCA"]]
    df["overround"] = inv.sum(axis=1)
    df[MARKET_COLS] = inv.div(df["overround"], axis=0).values
    return df


def load_all() -> pd.DataFrame:
    df = pd.concat([load_season(s, f) for s, f in SEASONS.items()], ignore_index=True)
    df = df.dropna(subset=["FTR", "AvgCH", "AvgCD", "AvgCA"])
    df["y"] = df["FTR"].map(RESULT_INDEX)
    df = add_market_probs(df)
    return df.sort_values(["Date", "Time"]).reset_index(drop=True)


if __name__ == "__main__":
    matches = load_all()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    matches.to_csv(PROCESSED / "matches.csv", index=False)
    print(matches.groupby("season").size().to_string())
    print(f"Saved {len(matches)} matches to {PROCESSED / 'matches.csv'}")