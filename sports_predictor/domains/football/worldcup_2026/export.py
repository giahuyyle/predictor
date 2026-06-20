from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    WORLD_CUP_2026_START,
    load_groups,
    load_results,
    load_worldcup_2026_matches,
    validate_worldcup_groups,
)
from .poisson import PoissonEloModel
from .tournament import WorldCupSimulator
from .visualize import (
    plot_group_stage_matches,
    plot_group_stage_odds,
    plot_playoff_bracket,
)


def fit_pre_worldcup_model() -> PoissonEloModel:
    return PoissonEloModel.fit(load_pre_worldcup_training_matches())


def load_pre_worldcup_training_matches() -> pd.DataFrame:
    matches = load_results()
    return matches[matches["date"] < WORLD_CUP_2026_START].copy()


def build_group_stage_predictions(
    model: PoissonEloModel,
    fixtures: pd.DataFrame,
    groups: pd.DataFrame,
) -> pd.DataFrame:
    team_to_group = dict(zip(groups["team"], groups["group"]))
    rows = []
    for fixture in fixtures.sort_values(["date", "home_team", "away_team"]).itertuples(index=False):
        prediction = model.predict_match(fixture.home_team, fixture.away_team, bool(fixture.neutral))
        predicted_home, predicted_away = prediction.most_likely_score
        actual_home = fixture.home_score if pd.notna(fixture.home_score) else np.nan
        actual_away = fixture.away_score if pd.notna(fixture.away_score) else np.nan
        actual_result = _result_label(actual_home, actual_away)
        predicted_result = _result_label(predicted_home, predicted_away)
        rows.append(
            {
                "date": pd.Timestamp(fixture.date).date().isoformat(),
                "group": team_to_group[fixture.home_team],
                "home_team": fixture.home_team,
                "away_team": fixture.away_team,
                "actual_home_score": actual_home,
                "actual_away_score": actual_away,
                "predicted_home_score": predicted_home,
                "predicted_away_score": predicted_away,
                "home_xg": prediction.home_xg,
                "away_xg": prediction.away_xg,
                "home_win_probability": prediction.home_win,
                "draw_probability": prediction.draw,
                "away_win_probability": prediction.away_win,
                "predicted_result": predicted_result,
                "actual_result": actual_result,
                "correct_result": (
                    predicted_result == actual_result if actual_result is not None else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def export_worldcup_predictions(
    out_dir: Path,
    runs: int = 20000,
    seed: int = 26,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    model = fit_pre_worldcup_model()
    fixtures = load_worldcup_2026_matches()
    groups = load_groups()
    validate_worldcup_groups(fixtures, groups)

    group_matches = build_group_stage_predictions(model, fixtures, groups)
    simulator = WorldCupSimulator(
        model,
        fixtures,
        groups,
        # Keep the tournament prediction pure: train before the World Cup and simulate every WC match.
        as_of=WORLD_CUP_2026_START - pd.Timedelta(days=1),
        seed=seed,
    )
    detailed = simulator.simulate_detailed(runs=runs)
    team_odds = detailed["team_odds"]
    knockout_matches = detailed["knockout_matches"]
    group_rankings = detailed["group_rankings"]

    paths = {
        "group_stage_matches_csv": out_dir / "group_stage_matches.csv",
        "team_odds_csv": out_dir / "worldcup_team_odds.csv",
        "knockout_matches_csv": out_dir / "knockout_matches.csv",
        "group_rankings_csv": out_dir / "group_rankings.csv",
        "group_stage_odds_png": out_dir / "group_stage_odds.png",
        "group_stage_matches_png": out_dir / "group_stage_matches.png",
        "playoff_bracket_png": out_dir / "playoff_bracket.png",
    }

    group_matches.to_csv(paths["group_stage_matches_csv"], index=False)
    team_odds.to_csv(paths["team_odds_csv"], index=False)
    knockout_matches.to_csv(paths["knockout_matches_csv"], index=False)
    group_rankings.to_csv(paths["group_rankings_csv"], index=False)

    plot_group_stage_odds(team_odds, groups, paths["group_stage_odds_png"])
    plot_group_stage_matches(group_matches, paths["group_stage_matches_png"])
    plot_playoff_bracket(knockout_matches, paths["playoff_bracket_png"])
    return paths


def _result_label(home_score: float, away_score: float) -> str | None:
    if pd.isna(home_score) or pd.isna(away_score):
        return None
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"
