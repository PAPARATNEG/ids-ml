import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import cicids_context as history
import ids_iot_context as iot
from ids_live_inference import Decisions, ENDPOINTS, LiveIDS
from run_ids import RunError
from run_live_ids import FlowJournal, capture_span, order_fragment


def frame_at(columns, times):
    row = dict.fromkeys(columns, 0)
    row.update({"Src IP": "192.0.2.1", "Dst IP": "192.0.2.2", "Src Port": 49152, "Dst Port": 9999,
                "Protocol": 6, "Flow Duration": 30_000_000, "Total TCP Flow Time": 65_000_000,
                "Total Fwd Packet": 4, "Total Bwd packets": 2, "Total Length of Fwd Packet": 5000,
                "ACK Flag Count": 1})
    return pd.DataFrame([{**row, "Timestamp": stamp} for stamp in times])


class LiveInferenceTest(unittest.TestCase):
    def classifier(self, max_rows, *, vertical_scan=False):
        classifier = LiveIDS.__new__(LiveIDS)
        model = Mock(predict_proba=Mock(side_effect=lambda x: np.tile([0.9, 0.1], (len(x), 1))))
        classifier.bundle = {"flow_columns": ["Protocol"], "feature_columns": ["Protocol"],
                             "thresholds": {"test": 0.5}, "pipeline": model}
        classifier.mode = "hybrid_ml_test"
        classifier.detector = {"models": {}, "thresholds": {"server_prior_30s": 10}, "general_threshold": 0.9}
        classifier.variant = "server_prior_30s"
        classifier.retry = None
        classifier.window = 300
        classifier.parent = {"models": {}, "settings": {"upload": {"uploads_prior_900s": 2}}, "general_threshold": 0.9}
        classifier.choices = {}
        classifier.authorized = {}
        classifier.vertical_scan = vertical_scan
        classifier.columns = set(history.INPUT_COLUMNS).union(iot.COLUMNS)
        classifier.frame = pd.DataFrame()
        classifier.base_available = np.empty(0, dtype=bool)
        classifier.anchors = np.empty(0, dtype=bool)
        classifier.completed_us = np.empty(0, dtype=np.int64)
        classifier.history_seconds = 900
        classifier.max_context_rows = max_rows
        return classifier, model

    def test_scoring_uses_previous_fragment_without_predicting_its_rows_again(self):
        classifier, model = self.classifier(10)
        first = frame_at(classifier.columns, ["2026-01-01 00:00:00", "2026-01-01 00:06:40"])
        second = frame_at(classifier.columns, ["2026-01-01 00:13:20"])
        self.assertEqual(classifier.classify(first).detectors["upload"].tolist(), [False, False])
        cutoff = int(np.datetime64("2026-01-01T00:13:20", "us").astype(np.int64))
        classifier.retain_history(cutoff, idle_seconds=30)
        self.assertEqual(len(classifier.frame), 2)
        self.assertEqual(classifier.classify(second).detectors["upload"].tolist(), [True])
        self.assertEqual([len(call.args[0]) for call in model.predict_proba.call_args_list], [2, 1])

    def test_vertical_scan_uses_ports_from_an_earlier_batch(self):
        classifier, _ = self.classifier(101, vertical_scan=True)
        timestamps = pd.date_range("2026-01-01", periods=101, freq="us").astype(str)
        frame = frame_at(classifier.columns, timestamps).assign(**{
            "Dst Port": range(10000, 10101), "Flow Duration": 0, "Total Fwd Packet": 1,
            "Total Bwd packets": 0, "Total Length of Fwd Packet": 0, "ACK Flag Count": 0,
            "SYN Flag Count": 1, "Flow Packets/s": np.inf,
        })

        self.assertFalse(classifier.classify(frame.iloc[:100]).detectors["vertical_scan"].any())
        self.assertEqual(classifier.classify(frame.iloc[100:]).detectors["vertical_scan"].tolist(), [True])


class FlowJournalTest(unittest.TestCase):
    def test_each_acknowledged_csv_row_is_seen_once(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            worker = output / "java.csv"
            columns = (*ENDPOINTS, "Flow Duration")
            model = Mock(columns=set(columns), classify=Mock(side_effect=lambda frame: Decisions(
                np.ones(len(frame), dtype=bool), {"test": np.ones(len(frame), dtype=bool)})))
            journal = FlowJournal(worker, output, model, live=False)
            frame = frame_at(columns, ["2026-01-01 10:00:00", "2026-01-01 10:00:30"])[list(columns)]
            frame.iloc[:1].to_csv(worker, index=False)
            self.assertEqual(journal.consume("first"), (1, 1, 1))
            self.assertEqual(journal.consume("second"), (0, 0, 0))
            frame.iloc[1:].to_csv(worker, mode="a", index=False, header=False)
            self.assertEqual(journal.consume("third"), (1, 1, 1))
            self.assertEqual(journal.consume("end"), (0, 0, 0))
            self.assertEqual(model.classify.call_count, 2)
            self.assertEqual((output / "stateful_Flow.csv").read_bytes(), worker.read_bytes())
            with (output / "alerts.csv").open(newline="", encoding="utf-8") as file:
                self.assertEqual([(row["row_index"], row["capture"]) for row in csv.DictReader(file)],
                                 [("0", "first"), ("1", "third")])


class FragmentOrderTest(unittest.TestCase):
    def test_capture_time_extracts_span_and_order(self):
        with TemporaryDirectory() as temp:
            logs = Path(temp)
            path = logs / "фрагмент.pcap"

            def capinfos(_command, log, _stage, **_kwargs):
                log.write_text(f"{path}\t1700000000.123456001\t1700000001.999999999\tFalse\n", encoding="utf-8")

            with patch("run_live_ids.run_command", side_effect=capinfos):
                self.assertEqual(capture_span(path, Path("capinfos.exe"), logs),
                                 (1_700_000_000_123_456, 1_700_000_001_999_999, False))

    def test_sort_is_applied_within_a_fragment_and_overlap_is_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            pcap = root / "part_001.pcap"
            pcap.write_bytes(b"unordered")
            tools = SimpleNamespace(capinfos=root / "capinfos.exe", editcap=root / "editcap.exe")
            tools.editcap.with_name("reordercap.exe").touch()

            def sort(command, _log, _stage, **_kwargs):
                command[2].write_bytes(b"ordered")

            with patch("run_live_ids.capture_span", return_value=(1000, 2000, False)), patch(
                    "run_live_ids.run_command", side_effect=sort) as command:
                with self.assertRaisesRegex(RunError, "пересекается"):
                    order_fragment(pcap, pcap, 1001, tools, root)
                command.assert_not_called()
                self.assertEqual(order_fragment(pcap, pcap, 1000, tools, root), (2000, True))
                self.assertEqual(pcap.read_bytes(), b"ordered")
