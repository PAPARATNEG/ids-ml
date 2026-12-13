import numpy as np
import pandas as pd
import unittest

import cicids_all_days as cicids
import run_botnet_ids as botnet


def small_day(flow, signature, labels):
    y = np.array([label != "BENIGN" for label in labels], dtype=np.int8)
    return cicids.Day(np.zeros((len(y), 1), dtype=np.float32), y, np.asarray(labels),
                      np.asarray(flow, dtype=np.uint64), np.asarray(signature, dtype=np.uint64))


class ReplayChecks(unittest.TestCase):
    def test_feature_input_works_without_a_label_column(self):
        row = {"StartTime": "2011/08/12 12:00:00.000000", "Dur": 2.0, "Proto": "tcp",
               "SrcAddr": "source", "DstAddr": "target", "Dport": "443", "Dir": "<->", "State": "CON",
               "TotPkts": 2, "TotBytes": 120, "SrcBytes": 60}
        data = pd.DataFrame([row])
        features, times, senders = botnet.features_and_times(data)
        self.assertEqual(list(features.columns), list(botnet.FEATURES))
        self.assertEqual(features.loc[0, "source_byte_fraction"], 0.5)
        self.assertEqual(features.loc[0, "dst_port_web"], 1)
        self.assertEqual(features.loc[0, "byte_rate"], 60)
        self.assertEqual(times.view("datetime64[us]")[0], np.datetime64("2011-08-12T12:00:02.000000"))
        self.assertEqual(senders.tolist(), ["source"])

    def test_offline_context_respects_completion_time_and_sender(self):
        raw = np.array([0.1, 0.9, 0.3, 0.4, 0.5, 0.2])
        times = np.array([3, 1, 1, 100, 4, 62]) * 1_000_000
        senders = np.array([0, 0, 0, 0, 1, 0])
        result = botnet.contextualize(raw, times, senders, 60)
        np.testing.assert_array_equal(result, [0.9, 0.9, 0.3, 0.4, 0.5, 0.2])

    def test_overlap_filter_preserves_heldout_and_excludes_matches_elsewhere(self):
        heldout = small_day([1, 2, 0], [100, 200, 300], ["Rare Attack", "BENIGN", "Rare Attack"])
        validation = small_day([1, 8, 0, 9], [101, 200, 202, 300], ["BENIGN"] * 4)
        keep, audit = cicids.no_overlap(validation, cicids.reserve(heldout))
        self.assertEqual(keep.tolist(), [False, False, True, False])
        self.assertEqual(audit["removed_rows"], 3)
        self.assertEqual(heldout.labels.tolist(), ["Rare Attack", "BENIGN", "Rare Attack"])

    def test_deduplicate_training_by_feature_and_binary_class(self):
        days = {"a": small_day([1, 2], [100, 200], ["BENIGN", "Attack"]),
                "b": small_day([3, 4, 5], [100, 100, 300], ["BENIGN", "Attack", "BENIGN"])}
        masks = {key: np.ones(len(day.y), dtype=bool) for key, day in days.items()}
        selected, duplicates = cicids.deduplicate_train(days, ("a", "b"), masks)
        self.assertEqual(duplicates, 1)
        self.assertEqual(selected["a"].tolist(), [0, 1])
        self.assertEqual(selected["b"].tolist(), [1, 2])

    def test_benign_only_test_day_reports_false_alerts(self):
        numbers = cicids.counts(np.array([0, 0]), np.array([True, False]))
        computed = cicids.rates(numbers)
        self.assertIsNone(computed["recall"])
        self.assertEqual(computed["false_positive_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
