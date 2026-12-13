import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import botnet_robust as robust


class BotnetRobustTests(unittest.TestCase):
    def test_persistence_never_uses_current_equal_time_or_expired_scores(self):
        times = np.array([0, 2, 2, 4, 9], dtype="int64")
        scores = np.array([0.3, 0.99, 0.4, 0.8, 1.0])
        np.testing.assert_array_equal(robust.earlier_peak(times, scores, 4), [0, 0.3, 0.3, 0.99, 0])

    def test_threshold_meets_budget_in_every_calibration_capture(self):
        frames = {"a": pd.DataFrame({"target": [0, 0, 0, 0, 1], "score": [0.1, 0.2, 0.3, 0.4, 0.6]}),
                  "b": pd.DataFrame({"target": [0, 0, 0, 0, 1], "score": [0.4, 0.5, 0.6, 0.7, 0.8]})}
        with patch.object(robust, "score", lambda bundle, frame: frame["score"].to_numpy()):
            threshold, per_capture = robust.calibrate({}, ("a", "b"), frames, 0.25)
        self.assertGreater(threshold, 0.6)
        self.assertLess(threshold, 0.7)
        for capture, frame in frames.items():
            false_alerts = frame.loc[frame["target"] == 0, "score"].ge(threshold).sum()
            self.assertLessEqual(false_alerts, per_capture[capture]["false_alerts_allowed"])

    def test_model_selection_does_not_reward_recall_over_false_alert_budget(self):
        rows = pd.DataFrame([
            {"variant": "loud", "family": "A", "recall": 0.99,
             "false_positive_rate": 0.01, "average_precision": 0.99},
            {"variant": "quiet", "family": "A", "recall": 0.51,
             "false_positive_rate": 0.001, "average_precision": 0.6},
        ])
        ranking = robust.rank_profiles(rows, budget=0.001, min_recall=0.5)
        self.assertEqual(ranking.iloc[0]["variant"], "quiet")
        self.assertEqual(ranking.iloc[1]["mean_family_recall_within_budget"], 0)

    def test_holdout_family_cannot_appear_in_development(self):
        plan = [{"capture": "01", "split": "development", "family": "BotA"},
                {"capture": "02", "split": "holdout", "family": "bota"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "holdout family"):
                robust.load_plan(path)


if __name__ == "__main__":
    unittest.main()
