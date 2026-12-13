import unittest

import numpy as np
import pandas as pd

from audit_sql_followup import followup_rows
from ids_http_context import FEATURES, WebFlows, build
from ids_http_response import needs_confirmation
from ids_http_retry import scores
from train_ids_http import cutoff


class HttpContextTest(unittest.TestCase):
    def test_reverse_flow_shares_the_same_causal_server_history(self):
        frames = pd.DataFrame({
            "Src IP": ["client", "server", "server"], "Dst IP": ["server", "client", "client"],
            "Src Port": [50000, 80, 80], "Dst Port": [80, 50001, 50002], "Protocol": [6, 6, 6],
            "Timestamp": ["2020-01-01 14:00:00", "2020-01-01 14:00:00", "2020-01-01 14:00:01"],
            "Flow Duration": [1, 1, 1], "Total Fwd Packet": [2, 1, 1], "Total Bwd packets": [1, 2, 2],
            "Total Length of Fwd Packet": [25, 100, 100], "Total Length of Bwd Packet": [100, 25, 25],
            "SYN Flag Count": [1, 1, 1], "RST Flag Count": [0, 0, 0], "FIN Flag Count": [1, 1, 1],
        })
        capture = build(frames)
        np.testing.assert_array_equal(capture.rows, [0, 1, 2])
        np.testing.assert_array_equal(capture.features[:, FEATURES.index("client_bytes")], [25, 25, 25])
        np.testing.assert_array_equal(capture.features[:, FEATURES.index("server_prior_30s")], [0, 0, 2])
        np.testing.assert_array_equal(capture.features[:, FEATURES.index("pair_shape_prior_30s")], [0, 0, 2])

    def test_calibration_keeps_tied_scores_below_an_exact_alert_allowance(self):
        scores = np.array([0.6, 0.6, 0.2, -np.inf])
        self.assertEqual(int((scores >= cutoff(scores, 1, 0.1)).sum()), 0)
        self.assertEqual(int((scores >= cutoff(scores, 2, 0.1)).sum()), 2)

    def test_only_earlier_unanswered_flows_add_to_retry_history(self):
        frame = pd.DataFrame({
            "Src IP": ["c", "c", "c", "c"], "Dst IP": ["s", "s", "s", "s"],
            "Src Port": [50000, 50001, 50002, 50003], "Dst Port": [80, 80, 80, 80], "Protocol": [6, 6, 6, 6],
            "Timestamp": ["2020-01-01 14:00:00", "2020-01-01 14:00:00", "2020-01-01 14:00:01", "2020-01-01 14:00:02"],
            "Flow Duration": [1, 1, 1, 1], "Total Fwd Packet": [3, 3, 3, 3], "Total Bwd packets": [0, 0, 1, 0],
            "Total Length of Fwd Packet": [20, 20, 20, 20], "Total Length of Bwd Packet": [0, 0, 30, 0],
            "SYN Flag Count": [1, 1, 1, 1], "RST Flag Count": [0, 0, 0, 0], "FIN Flag Count": [0, 0, 0, 0],
        })
        np.testing.assert_array_equal(scores(frame, build(frame)), [0, 0, -np.inf, 2])

    def test_only_large_responses_to_an_observed_request_need_confirmation(self):
        features = np.zeros((5, len(FEATURES)), dtype=np.float32)
        features[:, FEATURES.index("client_bytes")] = [32, 32, 20, 0, 33]
        features[:, FEATURES.index("server_bytes")] = [8192, 8191, 11595, 11595, 8192]
        flows = WebFlows(np.arange(5), np.zeros(5, dtype=np.int64), features, 5)
        np.testing.assert_array_equal(needs_confirmation(flows), [True, False, True, False, False])

    def test_followup_requires_an_earlier_original_alert_to_the_same_service(self):
        endpoints = pd.DataFrame({
            "Src IP": ["c", "c", "s", "c", "c", "c", "c", "other", "c"],
            "Dst IP": ["s", "s", "c", "s", "s", "s", "s", "s", "s"],
            "Src Port": [42000, 42001, 80, 42003, 42004, 42005, 42006, 42007, 42008],
            "Dst Port": [80, 80, 42002, 80, 80, 80, 443, 80, 80],
        })
        features = np.zeros((len(endpoints), len(FEATURES)), dtype=np.float32)
        features[:, FEATURES.index("client_bytes")] = 20
        features[:, FEATURES.index("server_bytes")] = 100
        features[3, FEATURES.index("server_bytes")] = 11595
        completed = np.array([0, 0, 1, 2, 300, 301, 299, 2, -1], dtype=np.int64) * 1_000_000
        flows = WebFlows(np.arange(len(endpoints)), completed, features, len(endpoints))
        anchors = np.arange(len(endpoints)) == 0
        np.testing.assert_array_equal(followup_rows(endpoints, flows, anchors, 300), [2, 4])


if __name__ == "__main__":
    unittest.main()
