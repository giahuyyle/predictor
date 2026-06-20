from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DomainSpec:
    key: str
    name: str
    sport: str
    package: str
    description: str
    cli_label: str


_DOMAINS: dict[str, DomainSpec] = {
    "worldcup-2026": DomainSpec(
        key="worldcup-2026",
        name="2026 FIFA World Cup",
        sport="football",
        package="sports_predictor.domains.football.worldcup_2026",
        description="International football World Cup match and tournament predictor.",
        cli_label="worldcup",
    )
}

_ALIASES = {
    "worldcup": "worldcup-2026",
    "world-cup": "worldcup-2026",
    "football-worldcup": "worldcup-2026",
}


def list_domains() -> list[DomainSpec]:
    return sorted(_DOMAINS.values(), key=lambda domain: domain.key)


def get_domain(key_or_alias: str) -> DomainSpec:
    key = _ALIASES.get(key_or_alias, key_or_alias)
    try:
        return _DOMAINS[key]
    except KeyError as exc:
        known = sorted(set(_DOMAINS) | set(_ALIASES))
        raise ValueError(f"Unknown domain '{key_or_alias}'. Known domains: {known}") from exc
