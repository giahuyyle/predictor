from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]
INTERNATIONAL_DATA_DIR = PROJECT_ROOT / "data" / "international_matches"
WORLDCUP_DATA_DIR = PROJECT_ROOT / "data" / "worldcup_2026"
WORLD_CUP_2026_START = pd.Timestamp("2026-06-11")


def load_former_names(path: Path | None = None) -> pd.DataFrame:
    path = path or INTERNATIONAL_DATA_DIR / "former_names.csv"
    former = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    return former


def load_results(
    path: Path | None = None,
    former_names_path: Path | None = None,
    normalize_names: bool = True,
) -> pd.DataFrame:
    path = path or INTERNATIONAL_DATA_DIR / "results.csv"
    matches = pd.read_csv(path, parse_dates=["date"])
    matches["home_score"] = pd.to_numeric(matches["home_score"], errors="coerce")
    matches["away_score"] = pd.to_numeric(matches["away_score"], errors="coerce")
    matches["neutral"] = matches["neutral"].astype(bool)

    if normalize_names:
        former = load_former_names(former_names_path)
        matches = normalize_match_names(matches, former)

    return matches


def normalize_match_names(matches: pd.DataFrame, former_names: pd.DataFrame) -> pd.DataFrame:
    if former_names.empty:
        return matches

    normalized = matches.copy()
    replacements: list[tuple[str, str, pd.Timestamp, pd.Timestamp]] = []
    for row in former_names.itertuples(index=False):
        replacements.append((row.former, row.current, row.start_date, row.end_date))

    for former, current, start, end in replacements:
        mask = normalized["date"].between(start, end)
        normalized.loc[mask & normalized["home_team"].eq(former), "home_team"] = current
        normalized.loc[mask & normalized["away_team"].eq(former), "away_team"] = current
    return normalized


def load_groups(path: Path | None = None) -> pd.DataFrame:
    path = path or WORLDCUP_DATA_DIR / "groups.csv"
    groups = pd.read_csv(path)
    required = {"group", "position", "team"}
    missing = required.difference(groups.columns)
    if missing:
        raise ValueError(f"groups.csv is missing columns: {sorted(missing)}")
    groups["group"] = groups["group"].astype(str)
    groups["position"] = groups["position"].astype(int)
    return groups.sort_values(["group", "position"]).reset_index(drop=True)


def load_result_overrides(path: Path | None = None) -> pd.DataFrame:
    path = path or WORLDCUP_DATA_DIR / "results_override.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "home_team", "away_team", "home_score", "away_score"])
    overrides = pd.read_csv(path, parse_dates=["date"])
    for column in ["home_score", "away_score"]:
        overrides[column] = pd.to_numeric(overrides[column], errors="coerce")
    return overrides


def apply_result_overrides(matches: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    if overrides.empty:
        return matches

    updated = matches.copy()
    key_cols = ["date", "home_team", "away_team"]
    indexed = updated.set_index(key_cols)

    for row in overrides.itertuples(index=False):
        key = (row.date, row.home_team, row.away_team)
        if key not in indexed.index:
            continue
        indexed.loc[key, "home_score"] = row.home_score
        indexed.loc[key, "away_score"] = row.away_score

    return indexed.reset_index()


def load_worldcup_2026_matches(
    results_path: Path | None = None,
    overrides_path: Path | None = None,
    normalize_names: bool = True,
) -> pd.DataFrame:
    matches = load_results(results_path, normalize_names=normalize_names)
    worldcup = matches[
        matches["tournament"].eq("FIFA World Cup") & matches["date"].dt.year.eq(2026)
    ].copy()
    worldcup = apply_result_overrides(worldcup, load_result_overrides(overrides_path))
    return worldcup.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)


def validate_worldcup_groups(fixtures: pd.DataFrame, groups: pd.DataFrame) -> None:
    fixture_teams = set(fixtures["home_team"]).union(fixtures["away_team"])
    group_teams = set(groups["team"])
    missing_from_groups = fixture_teams - group_teams
    missing_from_fixtures = group_teams - fixture_teams
    if missing_from_groups or missing_from_fixtures:
        raise ValueError(
            "World Cup group config does not match fixtures. "
            f"Missing from groups: {sorted(missing_from_groups)}. "
            f"Missing from fixtures: {sorted(missing_from_fixtures)}."
        )
