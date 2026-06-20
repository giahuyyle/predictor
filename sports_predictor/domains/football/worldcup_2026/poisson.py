from __future__ import annotations

from dataclasses import dataclass
from math import exp, factorial

import numpy as np
import pandas as pd

from .elo import EloConfig, EloState, TeamStats


@dataclass(frozen=True)
class MatchPrediction:
    home_team: str
    away_team: str
    home_xg: float
    away_xg: float
    home_win: float
    draw: float
    away_win: float
    most_likely_score: tuple[int, int]


class PoissonEloModel:
    def __init__(self, config: EloConfig | None = None, max_goals: int = 10):
        self.state = EloState(config or EloConfig())
        self.max_goals = max_goals

    @classmethod
    def fit(
        cls,
        matches: pd.DataFrame,
        as_of: str | pd.Timestamp | None = None,
        config: EloConfig | None = None,
        max_goals: int = 10,
    ) -> "PoissonEloModel":
        model = cls(config=config, max_goals=max_goals)
        training = matches.dropna(subset=["home_score", "away_score"]).copy()
        if as_of is not None:
            as_of_ts = pd.Timestamp(as_of)
            training = training[training["date"] <= as_of_ts]
        training = training.sort_values("date")
        for row in training.itertuples(index=False):
            model.update_from_row(row)
        return model

    def update_from_row(self, row: object) -> None:
        self.state.update_match(
            home_team=row.home_team,
            away_team=row.away_team,
            home_score=float(row.home_score),
            away_score=float(row.away_score),
            neutral=bool(row.neutral),
            tournament=getattr(row, "tournament", ""),
        )

    def expected_goals(self, home_team: str, away_team: str, neutral: bool = True) -> tuple[float, float]:
        avg = self.state.average_team_goals
        home_rating = self.state.rating(home_team)
        if not neutral:
            home_rating += self.state.config.home_advantage
        away_rating = self.state.rating(away_team)
        elo_multiplier = exp((home_rating - away_rating) / 650.0)

        home_stats = self.state.stats.get(home_team, TeamStats())
        away_stats = self.state.stats.get(away_team, TeamStats())
        home_attack = self._attack_factor(home_stats, avg)
        away_attack = self._attack_factor(away_stats, avg)
        home_defense_weakness = self._defense_weakness(home_stats, avg)
        away_defense_weakness = self._defense_weakness(away_stats, avg)

        home_xg = avg * home_attack * away_defense_weakness * elo_multiplier
        away_xg = avg * away_attack * home_defense_weakness / elo_multiplier
        return (float(np.clip(home_xg, 0.15, 5.5)), float(np.clip(away_xg, 0.15, 5.5)))

    def _attack_factor(self, stats: TeamStats, global_avg: float) -> float:
        if stats.matches == 0:
            return 1.0
        weight = stats.matches / (stats.matches + self.state.config.min_matches_for_stats)
        team_avg = stats.goals_for / stats.matches
        return (1.0 - weight) + weight * (team_avg / global_avg)

    def _defense_weakness(self, stats: TeamStats, global_avg: float) -> float:
        if stats.matches == 0:
            return 1.0
        weight = stats.matches / (stats.matches + self.state.config.min_matches_for_stats)
        team_avg = stats.goals_against / stats.matches
        return (1.0 - weight) + weight * (team_avg / global_avg)

    def score_matrix(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        home_xg, away_xg = self.expected_goals(home_team, away_team, neutral)
        home_probs = np.array([_poisson_pmf(i, home_xg) for i in range(self.max_goals + 1)])
        away_probs = np.array([_poisson_pmf(i, away_xg) for i in range(self.max_goals + 1)])
        matrix = np.outer(home_probs, away_probs)
        matrix = matrix / matrix.sum()
        return matrix, home_xg, away_xg

    def predict_match(self, home_team: str, away_team: str, neutral: bool = True) -> MatchPrediction:
        matrix, home_xg, away_xg = self.score_matrix(home_team, away_team, neutral)
        home_win = float(np.tril(matrix, -1).sum())
        draw = float(np.trace(matrix))
        away_win = float(np.triu(matrix, 1).sum())
        most_likely = np.unravel_index(np.argmax(matrix), matrix.shape)
        return MatchPrediction(
            home_team=home_team,
            away_team=away_team,
            home_xg=home_xg,
            away_xg=away_xg,
            home_win=home_win,
            draw=draw,
            away_win=away_win,
            most_likely_score=(int(most_likely[0]), int(most_likely[1])),
        )

    def sample_score(
        self,
        home_team: str,
        away_team: str,
        neutral: bool,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        matrix, _, _ = self.score_matrix(home_team, away_team, neutral)
        flat_index = rng.choice(matrix.size, p=matrix.ravel())
        home_goals, away_goals = np.unravel_index(flat_index, matrix.shape)
        return int(home_goals), int(away_goals)

    def choose_knockout_winner(
        self,
        home_team: str,
        away_team: str,
        neutral: bool,
        rng: np.random.Generator,
    ) -> str:
        home_score, away_score = self.sample_score(home_team, away_team, neutral, rng)
        if home_score > away_score:
            return home_team
        if away_score > home_score:
            return away_team

        prediction = self.predict_match(home_team, away_team, neutral)
        decisive = prediction.home_win + prediction.away_win
        if decisive <= 0:
            return home_team if rng.random() < 0.5 else away_team
        home_penalty_weight = prediction.home_win / decisive
        return home_team if rng.random() < home_penalty_weight else away_team


def _poisson_pmf(k: int, lam: float) -> float:
    return exp(-lam) * (lam**k) / factorial(k)
