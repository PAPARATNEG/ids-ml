from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ids_flow_rules import completion_times
from ids_scan_followup import ENDPOINTS, append_alerts, detect


def probes(count):
    return pd.DataFrame({"Timestamp": pd.date_range("2026-01-01", periods=count, freq="us"),
                         "Src IP": "192.0.2.1", "Dst IP": "192.0.2.2", "Src Port": 49152,
                         "Dst Port": range(1, count + 1), "Protocol": 6, "Flow Duration": 0,
                         "Total Fwd Packet": 1, "Total Bwd packets": 0, "Total Length of Fwd Packet": 0,
                         "Total Length of Bwd Packet": 0, "SYN Flag Count": 1, "ACK Flag Count": 0,
                         "Flow Packets/s": float("inf")})


class VerticalScanTest(unittest.TestCase):
    def test_requires_distinct_prior_ports_on_the_same_pair(self):
        frame = probes(107)
        frame["Dst Port"] = frame["Dst Port"].astype(float)
        frame.loc[100, "Timestamp"] = frame.loc[99, "Timestamp"]
        frame.loc[101, "Dst IP"] = "192.0.2.3"
        frame.loc[102, "Total Bwd packets"] = 1
        frame.loc[103, "SYN Flag Count"] = 0
        frame.loc[104, "Timestamp"] += pd.Timedelta(seconds=31)
        frame.loc[105, "Dst Port"] = 1.5

        self.assertEqual(detect(frame, *completion_times(frame)).nonzero()[0].tolist(), [106])
        frame.loc[:, "Dst Port"] = 80
        self.assertFalse(detect(frame, *completion_times(frame)).any())

    def test_isolated_syn_ack_replies_do_not_build_scan_history(self):
        frame = probes(101)
        frame.loc[:99, "ACK Flag Count"] = 1
        self.assertFalse(detect(frame, *completion_times(frame)).any())

    def test_merge_preserves_a_baseline_alarm_without_duplicating_it(self):
        with TemporaryDirectory() as directory:
            flows = Path(directory) / "capture.pcap_Flow.csv"
            alerts = Path(directory) / "alerts.csv"
            frame = probes(102)
            frame.to_csv(flows, index=False)
            baseline = frame.loc[[42, 100], list(ENDPOINTS)].assign(capture=flows.stem, detectors="general")
            baseline["row_index"] = baseline.index
            baseline[["capture", "row_index", *ENDPOINTS, "detectors"]].to_csv(alerts, index=False)

            self.assertEqual(append_alerts(flows, alerts), {"hits": 2, "new_alerts": 1})
            self.assertEqual(append_alerts(flows, alerts), {"hits": 2, "new_alerts": 0})
            merged = pd.read_csv(alerts).set_index("row_index")
            self.assertEqual(merged.detectors.to_dict(), {42: "general", 100: "general|vertical_scan",
                                                         101: "vertical_scan"})
