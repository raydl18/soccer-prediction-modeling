# Beating the Market? Poisson Match Models vs. Betting Odds in the Premier League

CS 4100 project. Can a model I build predict Premier League results (home win, draw, away win) as well as the betting market?

I fit a Poisson goals model (Maher, 1982) on the 2024-25 and 2025-26 seasons, then compare its forecasts with bookmakers' closing odds on the 2026-27 season so far (129 matches, through December 2).

## Result

| Forecast | Log loss | Brier |
|---|---|---|
| Uniform (1/3 each) | 1.0986 | 0.6667 |
| Base rates | 1.0799 | 0.6534 |
| Market (closing odds) | 1.0223 | 0.6135 |
| Poisson model | 1.0216 | 0.6112 |

Lower is better. The Poisson model clearly beats both baselines and is statistically tied with the market. It comes out slightly ahead, but a paired bootstrap puts the 95% interval for the log-loss gap at -0.035 to +0.031, so 129 matches can't separate the two. The full analysis, including calibration, is in `notebooks/02_analysis.ipynb`.

## Setup

Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running it

Run the scripts from inside `src/`, in this order. Each one prints its results and saves a CSV to `results/`.

```bash
cd src
python load.py       # combine the three seasons, convert odds to probabilities
python evaluate.py   # self-check of the scoring functions
python baseline.py   # uniform, base rates and market scores
python poisson.py    # fit the Poisson model and score it
python compare.py    # paired bootstrap: Poisson vs. market
```

Every script reads the raw CSVs directly, so they can also be run on their own. Then open the notebooks, with the `.venv` kernel selected:

- `notebooks/01_data.ipynb`: what's in the data and what the loader keeps
- `notebooks/02_analysis.ipynb`: decisions, results, bootstrap, calibration and next steps

## Layout

```
data/raw/        football-data.co.uk CSVs, one per season
src/
  load.py        load and clean the data, market probabilities from closing odds
  evaluate.py    log loss, Brier score, calibration table
  baseline.py    train/test split and the baseline forecasts
  poisson.py     Maher Poisson model: fitting, promoted teams, outcome probabilities
  compare.py     paired bootstrap of the Poisson vs. market gap
notebooks/       data walkthrough and analysis
results/         CSV output from the scripts and notebook
reports/         proposal and report PDFs
```

## Data

Match results and odds from [football-data.co.uk](https://www.football-data.co.uk/englandm.php), English Premier League, 2024-25 to 2026-27.

## References

- Maher (1982), "Modelling Association Football Scores"
- Dixon and Coles (1997), "Modelling Association Football Scores and Inefficiencies in the Football Betting Market"
