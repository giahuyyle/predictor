from __future__ import annotations

from pathlib import Path

import pandas as pd

from sports_predictor.domains.football.worldcup_2026.export import export_worldcup_predictions
from sports_predictor.domains.football.worldcup_2026.poisson import PoissonEloModel


def export_domain(domain: str, out_dir: Path, runs: int = 20000, seed: int = 26) -> dict[str, Path]:
    if domain not in {"worldcup", "worldcup-2026"}:
        raise ValueError(f"Unsupported domain for export: {domain}")
    return export_worldcup_predictions(out_dir=out_dir, runs=runs, seed=seed)


def prediction_to_response(prediction: object) -> dict[str, object]:
    return {
        key: value
        for key, value in vars(prediction).items()
        if isinstance(value, (str, int, float, tuple))
    }


def fit_model_from_matches(matches: pd.DataFrame) -> PoissonEloModel:
    return PoissonEloModel.fit(matches)
