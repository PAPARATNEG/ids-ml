import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import replay_ids as replay


class TestReplayIDS(unittest.TestCase):
    def test_label_free_cicids_replay_combines_alerts_across_chunks(self):
        features = [*replay.CORE_2017, *replay.RATE_FIELDS, *(f"feature_{i}" for i in range(74))]

        class Classifier:
            def predict_proba(self, matrix):
                attack = (matrix[:, 1] > 500).astype(np.float64)
                return np.column_stack((1 - attack, attack))

        values = {**dict.fromkeys(features, 0), "Protocol": 6, "Total Fwd Packet": 2,
                  "Total Bwd packets": 1, "Total Length of Fwd Packet": 100,
                  "Total Length of Bwd Packet": 40, "Src IP": "host-a", "Dst IP": "host-b", "Dst Port": 80}
        frame = pd.DataFrame([{**values, "Timestamp": f"2017-07-07 12:00:0{i}.000000", "Flow Duration": duration}
                              for i, duration in enumerate((100, 1000, 1000, 100))])
        bundle = {"feature_columns": features, "pipeline": Classifier(), "threshold": 0.5}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unlabeled.csv"
            frame.to_csv(path, index=False)
            data = replay.cicids_replay(path, bundle, np.nextafter(1.0, np.inf), 2)
            web_only = replay.WebOnlyPolicy(window_seconds=60, minimum_history_count=2, destination_port=80)
            limited = replay.cicids_replay(path, bundle, None, 2, web_only=web_only)
        self.assertEqual(data.decisions["general"].tolist(), [False, True, True, False])
        self.assertEqual(data.decisions["web_burst"].tolist(), [False, False, True, True])
        alerts = replay.attach_episodes(data.alerts, "sample")
        self.assertEqual(alerts["row_index"].tolist(), [1, 2, 3])
        self.assertEqual(alerts["detectors"].tolist(), ["general", "general|web_burst", "web_burst"])
        self.assertEqual(alerts["episode"].tolist(), [1, 1, 1])
        self.assertEqual(limited.alerts["row_index"].tolist(), [2, 3])
        self.assertEqual(limited.alerts["general_alert"].tolist(), [False, False])
        self.assertEqual(limited.alerts["general_score"].tolist(), [1.0, 0.0])

    def test_episodes_do_not_merge_interleaved_senders(self):
        alerts = pd.DataFrame({"row_index": [0, 1, 2, 3], "source": ["a", "b", "a", "a"],
                               "flow_completed": ["2017-07-07 12:00:00", "2017-07-07 12:00:01",
                                                  "2017-07-07 12:00:02", "2017-07-07 12:01:03"],
                               "general_alert": [True] * 4})
        result = replay.attach_episodes(alerts, "fixture")
        self.assertEqual(result["episode"].tolist(), [1, 2, 1, 3])

    def test_accuracy_excludes_unknown_and_unscored_labels_and_counts_overlap_once(self):
        data = replay.Replay(np.array([True, True, True, True, False]),
                             {"general": np.array([True, False, False, True, False]),
                              "web_burst": np.array([True, False, False, False, False])}, pd.DataFrame(), {})
        rows, labels = replay.evaluate("fixture", "cicids2017", data,
                                      pd.Series(["DDoS", "BENIGN", "Hulk", "unknown", "DDoS"]),
                                      np.array([True, True, True, False, True]), np.array([1, 0, 1, 0, 1]))
        combined = rows[0]
        self.assertEqual(combined["accuracy"], 2 / 3)
        self.assertEqual(combined["precision"], 1)
        self.assertEqual(combined["recall"], 0.5)
        self.assertEqual(combined["alerts_outside_known_labels"], 1)
        self.assertEqual(combined["known_rows_unscored"], 1)
        self.assertEqual(sum(row["detected"] for row in labels if row["decision"] == "combined"), 1)


if __name__ == "__main__":
    unittest.main()
