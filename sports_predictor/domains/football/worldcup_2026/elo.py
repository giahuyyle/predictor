from __future__ import annotations

from dataclasses import dataclass, field
from math import pow


MAJOR_TOURNAMENTS = {
    "FIFA World Cup": 1.35,
    "FIFA World Cup qualification": 1.15,
    "UEFA Euro": 1.2,
    "Copa América": 1.2,
    "African Cup of Nations": 1.15,
    "AFC Asian Cup": 1.15,
    "Gold Cup": 1.15,
    "UEFA Nations League": 1.05,
}


@dataclass(frozen=True)
class EloConfig:
    base_rating: float = 1500.0
    k_factor: float = 24.0
    home_advantage: float = 70.0
    min_matches_for_stats: int = 12


@dataclass
class TeamStats:
    matches: int = 0
    goals_for: float = 0.0
    goals_against: float = 0.0

    def add(self, scored: float, conceded: float) -> None:
        self.matches += 1
        self.goals_for += scored
        self.goals_against += conceded


@dataclass
class EloState:
    config: EloConfig = field(default_factory=EloConfig)
    ratings: dict[str, float] = field(default_factory=dict)
    stats: dict[str, TeamStats] = field(default_factory=dict)
    total_goals: float = 0.0
    total_team_games: int = 0

    def rating(self, team: str) -> float:
        return self.ratings.get(team, self.config.base_rating)

    def team_stats(self, team: str) -> TeamStats:
        return self.stats.setdefault(team, TeamStats())

    @property
    def average_team_goals(self) -> float:
        if self.total_team_games == 0:
            return 1.25
        return self.total_goals / self.total_team_games

    def expected_result(self, home_team: str, away_team: str, neutral: bool) -> float:
        home_rating = self.rating(home_team)
        if not neutral:
            home_rating += self.config.home_advantage
        away_rating = self.rating(away_team)
        return 1.0 / (1.0 + pow(10.0, (away_rating - home_rating) / 400.0))

    def update_match(
        self,
        home_team: str,
        away_team: str,
        home_score: float,
        away_score: float,
        neutral: bool,
        tournament: str = "",
    ) -> None:
        expected_home = self.expected_result(home_team, away_team, neutral)
        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5

        weight = MAJOR_TOURNAMENTS.get(tournament, 1.0)
        delta = self.config.k_factor * weight * (actual_home - expected_home)
        self.ratings[home_team] = self.rating(home_team) + delta
        self.ratings[away_team] = self.rating(away_team) - delta

        self.team_stats(home_team).add(home_score, away_score)
        self.team_stats(away_team).add(away_score, home_score)
        self.total_goals += float(home_score) + float(away_score)
        self.total_team_games += 2
