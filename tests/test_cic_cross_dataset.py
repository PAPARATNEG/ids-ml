import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import cic_cross_dataset as cross


class CrossDatasetTests(unittest.TestCase):
    def test_header_matches_real_2018_abbreviations_and_marks_missing_field(self):
        features = [*cross.SCAN_FIELDS, "Total TCP Flow Time"]
        values = [cross.ALIASES.get(name, name) for name in cross.SCAN_FIELDS]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerow([*values, "Label"])
            mapping, label = cross.header_mapping(features, path)
        self.assertEqual(label, "Label")
        self.assertEqual(mapping["Total Fwd Packet"], "Tot Fwd Pkts")
        self.assertEqual(mapping["Flow Bytes/s"], "Flow Byts/s")
        self.assertIsNone(mapping["Total TCP Flow Time"])

    def test_shared_features_have_microsecond_rates_and_ignore_flow_orientation(self):
        values = np.array([[6, 2_000_000, 10, 4, 1000, 40], [6, 2_000_000, 4, 10, 40, 1000]], dtype=float)
        x = cross.core_features(values)
        np.testing.assert_array_equal(x[0], x[1])
        self.assertEqual(x[0, cross.FEATURES.index("packets_per_second")], 7)
        self.assertEqual(x[0, cross.FEATURES.index("payload_bytes_per_second")], 520)
        counts = Counter()
        cross.rate_check(values, np.array([[7, 520], [7, 10]]), counts)
        self.assertEqual(counts["packet_rate_agreed"], 2)
        self.assertEqual(counts["payload_rate_agreed"], 1)

    def test_other_attack_labels_never_become_normal(self):
        labels = pd.Series(["BENIGN", " DoS-Hulk ", "DoS attacks-Hulk", "DDoS attacks-LOIC-HTTP",
                            "DDOS attack-HOIC", "DoS Hulk - Attempted", "Portscan", "Label", None])
        self.assertEqual(cross.normalize_label(labels).tolist(),
                         ["normal", "hulk", "hulk", "ddos", "ddos", "exclude", "exclude", "exclude", "exclude"])

    def test_training_sampling_is_capped_across_chunks(self):
        sample = cross.Sample(2)
        sample.add("normal", np.array([[1], [2]]), np.array([0.8, 0.3]))
        sample.add("normal", np.array([[3], [4]]), np.array([0.2, 0.9]))
        sample.add("hulk", np.array([[5]]), np.array([0.7]))
        self.assertEqual(set(sample.result()["normal"][:, 0]), {2, 3})
        self.assertEqual(sample.result()["hulk"][:, 0].tolist(), [5])


if __name__ == "__main__":
    unittest.main()
