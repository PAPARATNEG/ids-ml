import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from align_iot_labels import FLOW_HEADERS
from benchmark_live_ids import compare_labels
from run_live_ids import paced_fragments


class BenchmarkTest(unittest.TestCase):
    def test_paced_replay_keeps_release_times_when_processing_falls_behind(self):
        now = 100.0
        stats = {"peak_queue_depth": 0}
        paths = [Path(f"part_{index}.pcap") for index in range(3)]
        with patch("run_live_ids.perf_counter", side_effect=lambda: now), patch("run_live_ids.sleep") as sleep:
            replay = paced_fragments(paths, 0.1, stats)
            self.assertEqual(next(replay).ready_at, 100.0)
            now = 100.4
            fragments = list(replay)
        self.assertEqual([fragment.ready_at for fragment in fragments], [100.1, 100.2])
        self.assertEqual(stats["peak_queue_depth"], 2)
        sleep.assert_not_called()

    def test_quality_uses_unique_labeled_flows_and_counts_unscored_attacks_as_misses(self):
        flows = pd.DataFrame([
            ("192.0.2.1", "192.0.2.2", port, 1883, 6, "2026-01-01T00:00:00", 12000, 4, 3)
            for port in range(50001, 50007)
        ], columns=FLOW_HEADERS)
        reference = flows.assign(Label=["attack", "attack", "BENIGN", "BENIGN", "attack", "NeedManualLabel"])
        reference = pd.concat([reference, reference.iloc[[4]]], ignore_index=True)
        decisions = pd.DataFrame({"row_index": range(len(flows)), "classified": [1, 0, 1, 0, 1, 1],
                                  "detectors": ["mqtt", "", "general", "", "mqtt", "mqtt"]})
        counts = compare_labels(reference, flows, decisions, "attack")
        self.assertEqual([counts[key] for key in ("reference_attack", "matched_attack", "tp", "fn")], [4, 2, 1, 1])
        self.assertEqual([counts[key] for key in ("scored_benign", "fp", "unclassified_benign")], [1, 1, 1])
        self.assertEqual(counts["alerts_without_label"], 2)
        self.assertEqual(counts["recall"], 0.5)
        self.assertEqual(counts["fpr"], 1.0)

    def test_quality_keeps_each_attack_label_and_counts_union_of_detectors(self):
        frames = pd.DataFrame([
            ("192.0.2.1", "192.0.2.2", port, 1883, 6, "2026-01-01T00:00:00", 12000, 4, 3)
            for port in range(51001, 51006)
        ], columns=FLOW_HEADERS)
        reference = frames.assign(Label=["first", "second", "second", "BENIGN", "first"])
        decisions = pd.DataFrame({"row_index": range(4), "classified": [1, 1, 0, 1],
                                  "detectors": ["general|mqtt", "", "", ""]})
        counts = compare_labels(reference, frames.iloc[:4], decisions, ("first", "second"))
        self.assertEqual((counts["reference_attack"], counts["matched_attack"], counts["tp"]), (4, 3, 1))
        first, second = counts["by_type"]
        self.assertEqual((first["matched_share"], first["recall"]), (0.5, 1.0))
        self.assertEqual(json.loads(first["detectors"]), {"general": 1, "mqtt": 1})
        self.assertEqual((second["tp"], second["fn"], second["unclassified"]), (0, 2, 1))
