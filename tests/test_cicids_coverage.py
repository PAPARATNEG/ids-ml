import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import cicids_context as history
from cicids_coverage import session_signatures
from replay_cicids_coverage import replay_capture


class TestCoverage(unittest.TestCase):
    def test_distinct_counts_exclude_same_second_and_keep_boundary(self):
        times = np.array([4, 0, 4, 2, 1, 5])
        groups = np.array([7, 7, 7, 7, 7, 8])
        values = np.array([80, 80, 443, 443, 80, 443])
        expected = [[len(set(values[(groups == group) & (times >= time - window) & (times < time)]))
                     for window in (2, 4)] for time, group in zip(times, groups)]
        np.testing.assert_array_equal(history.previous_distinct(times, groups, values, (2, 4)), expected)

    def test_session_keeps_contiguous_slices_together_but_separates_idle_periods(self):
        flow = np.array([9, 9, 8, 9], dtype=np.uint64)
        end = np.array([10, 161, 17, 290], dtype=np.int64) * 1_000_000
        duration = np.array([4, 40, 4, 5], dtype=np.float64) * 1_000_000
        sessions = session_signatures(flow, end, duration, 0)
        self.assertEqual(sessions[0], sessions[1])
        self.assertNotEqual(sessions[0], sessions[2])
        self.assertNotEqual(sessions[1], sessions[3])
        self.assertFalse(np.intersect1d(sessions, session_signatures(flow, end, duration, 1)).size)

    def test_replay_can_score_context_without_a_label_column(self):
        features = [*history.CORE_2017, *history.RATE_FIELDS, history.TCP_LIFETIME,
                    *(f"feature_{i}" for i in range(73))]

        class FixtureModel:
            def predict_proba(self, matrix):
                recent = matrix[:, len(features) + history.FEATURES.index("pair_prior_5s")]
                score = np.where(recent > 0, 0.9, 0.1)
                return np.column_stack((1 - score, score))

        row = {**dict.fromkeys(features, 0), "Protocol": 6, "Total Fwd Packet": 2,
               "Total Bwd packets": 1, "Total Length of Fwd Packet": 100, "Total Length of Bwd Packet": 40,
               "Dst Port": 80, "Src IP": "host-a", "Dst IP": "host-b"}
        payload = pd.DataFrame([{**row, "Timestamp": f"2017-07-07 12:00:0{i}"} for i in (0, 2)])
        bundle = {"flow_columns": features, "feature_columns": [*features, *history.FEATURES],
                  "pipeline": FixtureModel(), "thresholds": {"0.00035": 0.5}, "fold": 0}
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "unlabeled.csv"
            payload.to_csv(file, index=False)
            result = replay_capture(file, "hybrid_ml_0.00035", {0: bundle}, 1, False)
        self.assertEqual(result.decisions["general"].tolist(), [False, True])
        self.assertEqual(result.alerts["row_index"].tolist(), [1])
        self.assertEqual(result.alerts["general_score"].tolist(), [0.9])


if __name__ == "__main__":
    unittest.main()
