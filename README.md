# World Cup Predictor

This project predicts 2026 World Cup matches and tournament outcomes from local international match data.

The first implementation uses:

- Elo ratings for team strength.
- Poisson score distributions for match scorelines.
- Monte Carlo simulation for group standings, knockout paths, and champion odds.
- A manual override CSV for live World Cup results that are newer than the bundled data.

## Usage

Run commands from the repo root.

```bash
python3 -m worldcup_predictor predict-match Brazil Morocco --neutral
python3 -m worldcup_predictor simulate-worldcup --runs 20000 --as-of 2026-06-20 --out predictions/worldcup_2026.csv
python3 -m worldcup_predictor evaluate --from 2018-01-01
python3 -m worldcup_predictor export-worldcup --runs 20000 --out-dir predictions
```

The simulator reads historical results from `data/international_matches/results.csv`, group definitions from `data/worldcup_2026/groups.csv`, and live score overrides from `data/worldcup_2026/results_override.csv`.

`export-worldcup` trains only on matches before June 11, 2026, then writes:

- `predictions/group_stage_matches.csv`
- `predictions/worldcup_team_odds.csv`
- `predictions/knockout_matches.csv`
- `predictions/group_rankings.csv`
- `predictions/group_stage_odds.png`
- `predictions/group_stage_matches.png`
- `predictions/playoff_bracket.png`

## Updating Live Results

Edit `data/worldcup_2026/results_override.csv` when the local fixture data is stale. Rows are matched by `date`, `home_team`, and `away_team`.

```csv
date,home_team,away_team,home_score,away_score
2026-06-20,Netherlands,Sweden,,
```

Leave scores blank for fixtures that should still be simulated.

## Notes

The round-of-32 bracket uses official group-slot constraints and a deterministic assignment for third-place qualifiers. Group ranking uses points, goal difference, goals scored, wins, then team name as a deterministic fallback.
