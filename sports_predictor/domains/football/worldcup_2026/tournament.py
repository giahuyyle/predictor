from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .poisson import PoissonEloModel

GROUPS = list("ABCDEFGHIJKL")


@dataclass(frozen=True)
class BracketSlot:
    slot: int
    home: str
    away: str


ROUND_NAMES = ["round_of_32", "round_of_16", "quarterfinal", "semifinal", "final"]


ROUND_OF_32_SLOTS = [
    BracketSlot(1, "2A", "2B"),
    BracketSlot(2, "1E", "3A/B/C/D/F"),
    BracketSlot(3, "1F", "2C"),
    BracketSlot(4, "1C", "2F"),
    BracketSlot(5, "1I", "3C/D/F/G/H"),
    BracketSlot(6, "2E", "2I"),
    BracketSlot(7, "1A", "3C/E/F/H/I"),
    BracketSlot(8, "1L", "3E/H/I/J/K"),
    BracketSlot(9, "1B", "3E/F/G/I/J"),
    BracketSlot(10, "1G", "3A/E/H/I/J"),
    BracketSlot(11, "2K", "2L"),
    BracketSlot(12, "1H", "2J"),
    BracketSlot(13, "1D", "3B/E/F/I/J"),
    BracketSlot(14, "1J", "2H"),
    BracketSlot(15, "1K", "3D/E/I/J/L"),
    BracketSlot(16, "2D", "2G"),
]


class WorldCupSimulator:
    def __init__(
        self,
        model: PoissonEloModel,
        fixtures: pd.DataFrame,
        groups: pd.DataFrame,
        as_of: str | pd.Timestamp | None = None,
        seed: int = 26,
    ):
        self.model = model
        self.fixtures = fixtures.copy().sort_values(["date", "home_team", "away_team"])
        self.groups = groups.copy()
        self.as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.max
        self.seed = seed
        self.team_to_group = dict(zip(self.groups["team"], self.groups["group"]))

    def simulate(self, runs: int = 20000) -> pd.DataFrame:
        return self.simulate_detailed(runs=runs)["team_odds"]

    def simulate_detailed(self, runs: int = 20000) -> dict[str, pd.DataFrame]:
        rng = np.random.default_rng(self.seed)
        teams = sorted(self.team_to_group)
        counts: dict[str, Counter[str]] = {
            "round_of_32": Counter(),
            "round_of_16": Counter(),
            "quarterfinal": Counter(),
            "semifinal": Counter(),
            "final": Counter(),
            "champion": Counter(),
        }
        group_rank_counts: Counter[tuple[str, int]] = Counter()
        match_counts: dict[str, dict[int, dict[str, Counter[str]]]] = {
            round_name: {} for round_name in ROUND_NAMES
        }

        for _ in range(runs):
            group_rankings = self._simulate_groups(rng)
            for rankings in group_rankings.values():
                for index, row in enumerate(rankings, start=1):
                    group_rank_counts[(str(row["team"]), index)] += 1

            r32 = self._build_round_of_32(group_rankings)
            self._add_counts(counts["round_of_32"], [team for fixture in r32 for team in fixture])

            r16 = self._play_recorded_round("round_of_32", r32, rng, match_counts)
            self._add_counts(counts["round_of_16"], r16)
            quarters = self._play_recorded_round("round_of_16", _pairwise(r16), rng, match_counts)
            self._add_counts(counts["quarterfinal"], quarters)
            semis = self._play_recorded_round("quarterfinal", _pairwise(quarters), rng, match_counts)
            self._add_counts(counts["semifinal"], semis)
            finalists = self._play_recorded_round("semifinal", _pairwise(semis), rng, match_counts)
            self._add_counts(counts["final"], finalists)
            champion = self._play_recorded_round("final", _pairwise(finalists), rng, match_counts)[0]
            counts["champion"][champion] += 1

        rows = []
        for team in teams:
            row = {"team": team, "group": self.team_to_group[team]}
            for column, counter in counts.items():
                row[column] = counter[team] / runs
            rows.append(row)

        team_odds = pd.DataFrame(rows).sort_values(
            ["champion", "final", "semifinal", "team"], ascending=[False, False, False, True]
        )
        return {
            "team_odds": team_odds,
            "knockout_matches": _knockout_counts_to_frame(match_counts, runs),
            "group_rankings": _group_rank_counts_to_frame(group_rank_counts, runs, self.team_to_group),
        }

    def _simulate_groups(self, rng: np.random.Generator) -> dict[str, list[dict[str, object]]]:
        rows: dict[str, dict[str, object]] = {
            team: {
                "team": team,
                "group": group,
                "points": 0,
                "goals_for": 0,
                "goals_against": 0,
                "goal_difference": 0,
                "wins": 0,
            }
            for team, group in self.team_to_group.items()
        }

        for fixture in self.fixtures.itertuples(index=False):
            if self._has_known_score(fixture):
                home_score = int(fixture.home_score)
                away_score = int(fixture.away_score)
            else:
                home_score, away_score = self.model.sample_score(
                    fixture.home_team, fixture.away_team, bool(fixture.neutral), rng
                )
            _apply_group_result(rows[fixture.home_team], rows[fixture.away_team], home_score, away_score)

        rankings: dict[str, list[dict[str, object]]] = {}
        for group in GROUPS:
            group_rows = [row for row in rows.values() if row["group"] == group]
            rankings[group] = sorted(group_rows, key=_group_sort_key)
        return rankings

    def _has_known_score(self, fixture: object) -> bool:
        return (
            pd.notna(fixture.home_score)
            and pd.notna(fixture.away_score)
            and pd.Timestamp(fixture.date) <= self.as_of
        )

    def _build_round_of_32(self, rankings: dict[str, list[dict[str, object]]]) -> list[tuple[str, str]]:
        qualified_thirds = sorted(
            [rankings[group][2] for group in GROUPS],
            key=_third_place_sort_key,
        )[:8]
        third_groups = [str(row["group"]) for row in qualified_thirds]
        third_assignments = _assign_third_place_slots(third_groups)

        fixtures: list[tuple[str, str]] = []
        for slot in ROUND_OF_32_SLOTS:
            fixtures.append(
                (
                    _resolve_bracket_token(slot.home, rankings, third_assignments, slot.slot),
                    _resolve_bracket_token(slot.away, rankings, third_assignments, slot.slot),
                )
            )
        return fixtures

    def _play_round(self, fixtures: list[tuple[str, str]], rng: np.random.Generator) -> list[str]:
        winners = []
        for home_team, away_team in fixtures:
            winners.append(self.model.choose_knockout_winner(home_team, away_team, True, rng))
        return winners

    def _play_recorded_round(
        self,
        round_name: str,
        fixtures: list[tuple[str, str]],
        rng: np.random.Generator,
        match_counts: dict[str, dict[int, dict[str, Counter[str]]]],
    ) -> list[str]:
        winners = []
        for index, (home_team, away_team) in enumerate(fixtures, start=1):
            winner = self.model.choose_knockout_winner(home_team, away_team, True, rng)
            slot = match_counts[round_name].setdefault(
                index,
                {"home": Counter(), "away": Counter(), "winner": Counter()},
            )
            slot["home"][home_team] += 1
            slot["away"][away_team] += 1
            slot["winner"][winner] += 1
            winners.append(winner)
        return winners

    @staticmethod
    def _add_counts(counter: Counter[str], teams: list[str]) -> None:
        for team in teams:
            counter[team] += 1


def _apply_group_result(
    home: dict[str, object],
    away: dict[str, object],
    home_score: int,
    away_score: int,
) -> None:
    home["goals_for"] = int(home["goals_for"]) + home_score
    home["goals_against"] = int(home["goals_against"]) + away_score
    away["goals_for"] = int(away["goals_for"]) + away_score
    away["goals_against"] = int(away["goals_against"]) + home_score
    home["goal_difference"] = int(home["goals_for"]) - int(home["goals_against"])
    away["goal_difference"] = int(away["goals_for"]) - int(away["goals_against"])

    if home_score > away_score:
        home["points"] = int(home["points"]) + 3
        home["wins"] = int(home["wins"]) + 1
    elif home_score < away_score:
        away["points"] = int(away["points"]) + 3
        away["wins"] = int(away["wins"]) + 1
    else:
        home["points"] = int(home["points"]) + 1
        away["points"] = int(away["points"]) + 1


def _group_sort_key(row: dict[str, object]) -> tuple[int, int, int, int, str]:
    return (
        -int(row["points"]),
        -int(row["goal_difference"]),
        -int(row["goals_for"]),
        -int(row["wins"]),
        str(row["team"]),
    )


def _third_place_sort_key(row: dict[str, object]) -> tuple[int, int, int, int, str]:
    return _group_sort_key(row)


def _resolve_bracket_token(
    token: str,
    rankings: dict[str, list[dict[str, object]]],
    third_assignments: dict[int, str],
    slot: int,
) -> str:
    rank = token[0]
    group = token[1:]
    if rank == "1":
        return str(rankings[group][0]["team"])
    if rank == "2":
        return str(rankings[group][1]["team"])
    if rank == "3":
        assigned_group = third_assignments[slot]
        return str(rankings[assigned_group][2]["team"])
    raise ValueError(f"Unknown bracket token: {token}")


def _assign_third_place_slots(third_groups: list[str]) -> dict[int, str]:
    third_slots = [
        (slot.slot, slot.away[1:].split("/"))
        for slot in ROUND_OF_32_SLOTS
        if slot.away.startswith("3")
    ]

    ranked_groups = list(third_groups)

    def backtrack(index: int, remaining: set[str], assignments: dict[int, str]) -> dict[int, str] | None:
        if index == len(third_slots):
            return assignments.copy()
        slot, allowed = third_slots[index]
        for group in ranked_groups:
            if group in remaining and group in allowed:
                assignments[slot] = group
                remaining.remove(group)
                result = backtrack(index + 1, remaining, assignments)
                if result is not None:
                    return result
                remaining.add(group)
                assignments.pop(slot, None)
        return None

    assignments = backtrack(0, set(ranked_groups), {})
    if assignments is None:
        raise ValueError(f"Could not assign third-place groups to bracket slots: {third_groups}")
    return assignments


def _pairwise(teams: list[str]) -> list[tuple[str, str]]:
    if len(teams) % 2 != 0:
        raise ValueError("Cannot create fixtures from an odd number of teams.")
    return [(teams[i], teams[i + 1]) for i in range(0, len(teams), 2)]


def _counter_top(counter: Counter[str]) -> tuple[str, int]:
    if not counter:
        return "", 0
    return counter.most_common(1)[0]


def _knockout_counts_to_frame(
    match_counts: dict[str, dict[int, dict[str, Counter[str]]]],
    runs: int,
) -> pd.DataFrame:
    rows = []
    for round_name in ROUND_NAMES:
        for match_number in sorted(match_counts[round_name]):
            slot = match_counts[round_name][match_number]
            home_team, home_count = _counter_top(slot["home"])
            away_team, away_count = _counter_top(slot["away"])
            winner, winner_count = _counter_top(slot["winner"])
            rows.append(
                {
                    "round": round_name,
                    "match": match_number,
                    "home_team": home_team,
                    "home_participant_probability": home_count / runs,
                    "away_team": away_team,
                    "away_participant_probability": away_count / runs,
                    "likely_winner": winner,
                    "winner_probability": winner_count / runs,
                }
            )
    return pd.DataFrame(rows)


def _group_rank_counts_to_frame(
    group_rank_counts: Counter[tuple[str, int]],
    runs: int,
    team_to_group: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for (team, rank), count in sorted(group_rank_counts.items()):
        rows.append(
            {
                "team": team,
                "group": team_to_group[team],
                "rank": rank,
                "probability": count / runs,
            }
        )
    return pd.DataFrame(rows)
