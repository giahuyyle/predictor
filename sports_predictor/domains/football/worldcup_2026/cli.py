from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    load_groups,
    load_results,
    load_worldcup_2026_matches,
    validate_worldcup_groups,
)
from .export import export_worldcup_predictions
from .poisson import PoissonEloModel
from .tournament import WorldCupSimulator


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="worldcup-predictor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict = subparsers.add_parser("predict-match", help="Predict a single match.")
    predict.add_argument("home_team")
    predict.add_argument("away_team")
    predict.add_argument("--date", default="2026-06-20")
    predict.add_argument("--neutral", action="store_true")

    simulate = subparsers.add_parser("simulate-worldcup", help="Simulate the 2026 World Cup.")
    simulate.add_argument("--runs", type=int, default=20000)
    simulate.add_argument("--as-of", default="2026-06-20")
    simulate.add_argument("--seed", type=int, default=26)
    simulate.add_argument("--out", type=Path)

    evaluate = subparsers.add_parser("evaluate", help="Backtest the model on historical matches.")
    evaluate.add_argument("--from", dest="from_date", default="2018-01-01")

    export = subparsers.add_parser("export-worldcup", help="Export 2026 World Cup CSVs and PNGs.")
    export.add_argument("--runs", type=int, default=20000)
    export.add_argument("--seed", type=int, default=26)
    export.add_argument("--out-dir", type=Path, default=Path("predictions"))

    args = parser.parse_args(argv)
    if args.command == "predict-match":
        _predict_match(args)
    elif args.command == "simulate-worldcup":
        _simulate_worldcup(args)
    elif args.command == "evaluate":
        _evaluate(args)
    elif args.command == "export-worldcup":
        _export_worldcup(args)


def _predict_match(args: argparse.Namespace) -> None:
    matches = load_results()
    model = PoissonEloModel.fit(matches, as_of=args.date)
    prediction = model.predict_match(args.home_team, args.away_team, neutral=args.neutral)

    print(f"{prediction.home_team} vs {prediction.away_team}")
    print(f"xG: {prediction.home_xg:.2f} - {prediction.away_xg:.2f}")
    print(
        "Probabilities: "
        f"home {prediction.home_win:.1%}, "
        f"draw {prediction.draw:.1%}, "
        f"away {prediction.away_win:.1%}"
    )
    print(f"Most likely score: {prediction.most_likely_score[0]}-{prediction.most_likely_score[1]}")


def _simulate_worldcup(args: argparse.Namespace) -> None:
    all_matches = load_results()
    model = PoissonEloModel.fit(all_matches, as_of=args.as_of)
    fixtures = load_worldcup_2026_matches()
    groups = load_groups()
    validate_worldcup_groups(fixtures, groups)

    simulator = WorldCupSimulator(model, fixtures, groups, as_of=args.as_of, seed=args.seed)
    table = simulator.simulate(runs=args.runs)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"Wrote {args.out}")

    display = table.head(20).copy()
    for col in ["round_of_32", "round_of_16", "quarterfinal", "semifinal", "final", "champion"]:
        display[col] = display[col].map(lambda value: f"{value:.1%}")
    print(display.to_string(index=False))


def _evaluate(args: argparse.Namespace) -> None:
    matches = load_results().dropna(subset=["home_score", "away_score"]).sort_values("date")
    cutoff = pd.Timestamp(args.from_date)
    train = matches[matches["date"] < cutoff]
    test = matches[matches["date"] >= cutoff]
    model = PoissonEloModel.fit(train)

    rows = []
    for row in test.itertuples(index=False):
        prediction = model.predict_match(row.home_team, row.away_team, bool(row.neutral))
        probs = np.array([prediction.home_win, prediction.draw, prediction.away_win])
        actual_index = _actual_result_index(row.home_score, row.away_score)
        predicted_index = int(np.argmax(probs))
        rows.append(
            {
                "date": row.date,
                "tournament": row.tournament,
                "correct": predicted_index == actual_index,
                "log_loss": -float(np.log(max(probs[actual_index], 1e-12))),
            }
        )
        model.update_from_row(row)

    results = pd.DataFrame(rows)
    print(f"Matches evaluated: {len(results)}")
    print(f"Accuracy: {results['correct'].mean():.3f}")
    print(f"Log loss: {results['log_loss'].mean():.3f}")
    worldcup = results[results["tournament"].eq("FIFA World Cup")]
    if not worldcup.empty:
        print(f"World Cup matches: {len(worldcup)}")
        print(f"World Cup accuracy: {worldcup['correct'].mean():.3f}")
        print(f"World Cup log loss: {worldcup['log_loss'].mean():.3f}")


def _export_worldcup(args: argparse.Namespace) -> None:
    paths = export_worldcup_predictions(args.out_dir, runs=args.runs, seed=args.seed)
    for label, path in paths.items():
        print(f"{label}: {path}")


def _actual_result_index(home_score: float, away_score: float) -> int:
    if home_score > away_score:
        return 0
    if home_score < away_score:
        return 2
    return 1


if __name__ == "__main__":
    main()
