import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from worldcup_predictor.data import (
    WORLD_CUP_2026_START,
    load_groups,
    load_worldcup_2026_matches,
)
from worldcup_predictor.elo import EloConfig
from worldcup_predictor.export import (
    build_group_stage_predictions,
    export_worldcup_predictions,
    fit_pre_worldcup_model,
    load_pre_worldcup_training_matches,
)
from worldcup_predictor.poisson import PoissonEloModel
from worldcup_predictor.tournament import (
    _apply_group_result,
    _assign_third_place_slots,
    _group_sort_key,
)


class PredictorTests(unittest.TestCase):
    def test_elo_update_rewards_winner(self):
        model = PoissonEloModel(EloConfig(k_factor=24))
        model.state.update_match("A", "B", 2, 0, neutral=True, tournament="Friendly")
        self.assertGreater(model.state.rating("A"), 1500)
        self.assertLess(model.state.rating("B"), 1500)

    def test_poisson_probabilities_normalize(self):
        model = PoissonEloModel()
        matrix, _, _ = model.score_matrix("A", "B", neutral=True)
        self.assertAlmostEqual(float(matrix.sum()), 1.0, places=8)
        prediction = model.predict_match("A", "B", neutral=True)
        self.assertAlmostEqual(
            prediction.home_win + prediction.draw + prediction.away_win,
            1.0,
            places=8,
        )

    def test_group_sorting_uses_points_goal_difference_goals_for(self):
        rows = {
            "A": {"team": "A", "group": "X", "points": 0, "goals_for": 0, "goals_against": 0, "goal_difference": 0, "wins": 0},
            "B": {"team": "B", "group": "X", "points": 0, "goals_for": 0, "goals_against": 0, "goal_difference": 0, "wins": 0},
            "C": {"team": "C", "group": "X", "points": 0, "goals_for": 0, "goals_against": 0, "goal_difference": 0, "wins": 0},
        }
        _apply_group_result(rows["A"], rows["B"], 2, 0)
        _apply_group_result(rows["C"], rows["A"], 1, 1)
        ranked = sorted(rows.values(), key=_group_sort_key)
        self.assertEqual(ranked[0]["team"], "A")

    def test_third_place_assignment_covers_all_qualified_groups(self):
        assignments = _assign_third_place_slots(["A", "B", "C", "D", "E", "F", "G", "H"])
        self.assertEqual(set(assignments.values()), set("ABCDEFGH"))
        self.assertEqual(len(assignments), 8)

    def test_fit_can_predict_from_dataframe(self):
        matches = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2020-01-01"),
                    "home_team": "A",
                    "away_team": "B",
                    "home_score": 3,
                    "away_score": 1,
                    "neutral": True,
                    "tournament": "Friendly",
                }
            ]
        )
        model = PoissonEloModel.fit(matches)
        rng = np.random.default_rng(1)
        home_score, away_score = model.sample_score("A", "B", True, rng)
        self.assertIsInstance(home_score, int)
        self.assertIsInstance(away_score, int)

    def test_pre_worldcup_training_excludes_worldcup_matches(self):
        training = load_pre_worldcup_training_matches()
        self.assertLess(training["date"].max(), WORLD_CUP_2026_START)
        self.assertFalse(
            (
                training["tournament"].eq("FIFA World Cup")
                & training["date"].dt.year.eq(2026)
            ).any()
        )

    def test_group_stage_predictions_cover_all_fixtures(self):
        model = fit_pre_worldcup_model()
        fixtures = load_worldcup_2026_matches()
        groups = load_groups()
        predictions = build_group_stage_predictions(model, fixtures, groups)
        self.assertEqual(len(predictions), 72)
        probability_sum = (
            predictions["home_win_probability"]
            + predictions["draw_probability"]
            + predictions["away_win_probability"]
        )
        self.assertTrue(np.allclose(probability_sum, 1.0))

    def test_export_worldcup_creates_csvs_and_images(self):
        with TemporaryDirectory() as tmp:
            paths = export_worldcup_predictions(Path(tmp), runs=10, seed=1)
            for path in paths.values():
                self.assertTrue(path.exists(), path)
                self.assertGreater(path.stat().st_size, 0, path)

            group_matches = pd.read_csv(paths["group_stage_matches_csv"])
            knockout = pd.read_csv(paths["knockout_matches_csv"])
            self.assertEqual(len(group_matches), 72)
            self.assertEqual(
                set(knockout["round"]),
                {"round_of_32", "round_of_16", "quarterfinal", "semifinal", "final"},
            )


if __name__ == "__main__":
    unittest.main()
