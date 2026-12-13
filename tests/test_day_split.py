import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import preprocess_cicids2017_improved as preprocess
import train_models as training


class DaySplitTests(unittest.TestCase):
    def test_cross_split_filtering_and_friday_annotation_alignment(self):
        # Один Flow ID может встречаться с разными признаками. Одинаковые признаки
        # могут встречаться у строк с разными Flow ID и метками.
        inputs = {
            "monday": [("a", "BENIGN", 0), ("b", "BENIGN", 1)],
            "tuesday": [("c", "Attack A", 2)],
            "wednesday": [("d", "BENIGN", 3)],
            "thursday": [("a", "Attack B", 4), ("e", "Attack B", -0.0),
                         ("f", "BENIGN", 5), ("g", "Attack B", 6)],
            "friday": [("h", "Attack C", 4), ("g", "BENIGN", 7),
                       ("j", "Attack C - Attempted", 8), ("k", "BENIGN", 9),
                       ("l", "Attack C", 10), ("m", "Attack C", 11),
                       ("n", "Attack D", 12)],
        }
        with tempfile.TemporaryDirectory() as workdir:
            source = Path(workdir) / "data"
            source.mkdir()
            out = Path(workdir) / "prepared"
            for day, rows in inputs.items():
                pd.DataFrame([{"Flow ID": flow_id, "Label": label, "Attempted Category": 0,
                               "Protocol": 6, "Feature": value} for flow_id, label, value in rows]).to_csv(
                    source / f"{day}.csv", index=False)
            args = preprocess.parse_args(["--input-dir", str(source), "--output-dir", str(out),
                                          "--split-by", "day", "--chunksize", "2"])
            self.assertEqual(preprocess.run(args), 0)
            report = training.read_json(out / "report.json")
            self.assertEqual([report["splits"][split]["rows"] for split in preprocess.SPLIT_NAMES],
                             [4, 2, 4])
            overlap = report["cross_split_overlap"]["by_split"]
            for split in ("valid", "test"):
                self.assertEqual(overlap[split]["earlier_flow_id_match_rows"], 1)
                self.assertEqual(overlap[split]["earlier_feature_match_rows"], 1)
                self.assertEqual(overlap[split]["cross_split_removed_rows"], 2)
            annotation = out / preprocess.TEST_ANNOTATIONS
            self.assertEqual(training.sha256(annotation), report["test_annotations"]["sha256"])
            x, y, _ = training.load_split(out / "test.csv", ["Protocol", "Feature"], "target")
            np.testing.assert_array_equal(x[:, 1], [9, 10, 11, 12])
            scores = training.attack_category_scores(annotation, y, np.array([0.6, 0.3, 0.8, 0.1]),
                                                     0.5, report["retained_labels_by_split"]["train"])
            self.assertEqual(scores["category"].tolist(), ["Attack C", "Attack D"])
            self.assertEqual(scores["missed_attacks"].tolist(), [1, 1])
            self.assertEqual(scores["recall"].tolist(), [0.5, 0.0])
            self.assertEqual(scores["category_present_in_train"].tolist(), [False, False])
            with self.assertRaisesRegex(ValueError, "do not align"):
                training.attack_category_scores(annotation, y[::-1], np.zeros(len(y)), 0.5, [])


if __name__ == "__main__":
    unittest.main()
