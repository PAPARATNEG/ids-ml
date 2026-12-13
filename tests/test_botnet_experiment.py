import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import botnet_experiment as experiment


class BotnetExperimentTests(unittest.TestCase):
    def test_history_excludes_current_future_and_equal_timestamps(self):
        seconds = np.array([0, 2, 4, 4, 7, 9], dtype=np.int64)
        endpoints = np.array([0, 1, 0, 2, 1, 0])
        observed = experiment.rolling_history(seconds * 1_000_000, endpoints,
                                              np.array([2, 3, 5]), 5_000_000)
        np.testing.assert_array_equal(observed[:, :3], [[2, 2, 1], [2, 2, 0], [3, 3, 1]])
        np.testing.assert_allclose(observed[:, 3:], [[2, 0], [2, 0], [1.5, 1.5]])

    def test_capture_is_sorted_by_end_and_unlabeled_flows_only_give_context(self):
        base = pd.Timestamp("2011-08-15 12:00:00")
        flows = [
            (0, 20, "A", "X", "flow=Background"),
            (3, 0, "A", "Y", "flow=Background"),
            (3, 0, "B", "Y", "flow=Background"),
            (4, 0, "A", "Y", "flow=From-Botnet-example"),
            (4, 0, "B", "Y", "flow=From-Normal-example"),
            (4, 1, "A", "Y", "flow=To-Botnet-example"),
        ]
        data = pd.DataFrame([{"StartTime": (base + pd.Timedelta(seconds=start)).strftime("%Y/%m/%d %H:%M:%S.%f"),
                              "Dur": duration, "Proto": "tcp", "SrcAddr": src,
                              "DstAddr": dst, "TotPkts": 2, "TotBytes": 120,
                              "SrcBytes": 60, "Label": label}
                             for start, duration, src, dst, label in flows])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.binetflow"
            data.to_csv(path, index=False)
            rows, _, counts = experiment.capture_frame(path, window_seconds=60)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows["target"].tolist(), [1, 0])
        self.assertEqual(rows["prior_flows"].tolist(), [1, 1])
        self.assertEqual(counts["valid_history_rows"], 6)
        self.assertNotIn("SrcAddr", rows.columns)

    def test_threshold_respects_false_alert_budget_with_ties(self):
        target = np.array([0, 0, 0, 0, 1, 1, 1])
        scores = np.array([0.8, 0.6, 0.6, 0.2, 0.9, 0.7, 0.6])
        threshold, allowed = experiment.threshold_for_fpr(target, scores, target_fpr=0.5)
        self.assertEqual(allowed, 2)
        outcome = experiment.metric_row("fixture", "valid", "all", target, scores, threshold)
        self.assertEqual(outcome["false_alerts"], 1)
        self.assertEqual(outcome["detected"], 2)
        self.assertGreater(threshold, 0.6)

    def test_holds_out_families_across_splits(self):
        with self.assertRaisesRegex(ValueError, "families overlap"):
            experiment.validate_sources([
                {"capture": "01", "split": "train", "family": "A"},
                {"capture": "02", "split": "valid", "family": "B"},
                {"capture": "03", "split": "test", "family": "a"},
            ])


if __name__ == "__main__":
    unittest.main()
