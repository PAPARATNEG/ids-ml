import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import cic_traffic_history as history
import cic_web_burst as burst


class TrafficHistoryTests(unittest.TestCase):
    def test_counts_respect_group_order_expiry_and_exclude_same_second(self):
        seconds = np.array([3, 0, 3, 2, 1, 5], dtype=np.int64)
        group = np.array([5, 5, 5, 6, 5, 5], dtype=np.int64)
        query = np.array([5, 0, 2, 3])
        data = history.earlier_counts(seconds, group, query, (1, 2, 5))
        expected = [[np.count_nonzero((group == group[row]) & (seconds >= seconds[row] - window)
                                      & (seconds < seconds[row])) for window in (1, 2, 5)] for row in query]
        np.testing.assert_array_equal(data, expected)

    def test_unscored_rows_feed_history_instead_of_using_labels_as_features(self):
        initial = {"Protocol": 6, "Flow Duration": 500, "Total Fwd Packet": 2, "Total Bwd packets": 1,
                   "Total Length of Fwd Packet": 100, "Total Length of Bwd Packet": 40, "Dst Port": 80,
                   "Src IP": "test-source", "Dst IP": "test-destination", "Flow Bytes/s": 280000,
                   "Flow Packets/s": 6000}
        rows = [dict(initial, Timestamp="2017-07-07 12:00:00.000000", Label="Unscored"),
                dict(initial, Timestamp="2017-07-07 12:00:01.000000", Label="DDoS"),
                dict(initial, Timestamp="2017-07-07 12:00:01.000000", Label="BENIGN"),
                dict(initial, Timestamp="2017-07-07 12:00:02.000000", Label="BENIGN", **{"Dst Port": 9000})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            found = burst.capture_frame(path, 2017, "ddos", [], chunksize=2)
        self.assertEqual(found.y.tolist(), [1, 0, 0])
        self.assertEqual(found.meta["web_context_rows"], 3)
        np.testing.assert_array_equal(found.x[:, burst.FEATURES.index(burst.PRIMARY)], [1, 1, 0])

    def test_joint_calibration_applies_budget_across_web_rules(self):
        x = np.zeros((3000, len(burst.FEATURES)), dtype=np.float32)
        for column in range(x.shape[1]):
            x[column, column] = 100
        reference = burst.Observed(x, np.zeros(len(x), dtype=np.int8), {})
        individual, joint = burst.calibrate([reference], 0.001)
        self.assertTrue(((reference.x >= individual).mean(axis=0) <= 0.001).all())
        self.assertLessEqual((reference.x >= joint).any(axis=1).mean(), 0.001)


if __name__ == "__main__":
    unittest.main()
