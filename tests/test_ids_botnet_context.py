import unittest

import numpy as np
import pandas as pd

from ids_botnet_context import FEATURES, build
from ids_flow_rules import completion_times, scan, upload


def frame(rows):
    columns = ["Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp", "SYN Flag Count", "ACK Flag Count"]
    return pd.DataFrame(rows, columns=columns).assign(**{
        "Protocol": 6, "Flow Duration": 0, "Total Fwd Packet": 1, "Total Bwd packets": 1,
        "Total Length of Fwd Packet": 10, "Total Length of Bwd Packet": 0,
        "RST Flag Count": 1, "FIN Flag Count": 0, "PSH Flag Count": 0,
    })


class BotnetContextTest(unittest.TestCase):
    def test_telnet_orients_replies_and_excludes_same_second(self):
        observed = build(frame([
            ["client", "server", 42000, 23, "2020-01-01 14:00:00", 1, 0],
            ["server", "client", 23, 42001, "2020-01-01 14:00:00", 1, 0],
            ["server", "client", 23, 42002, "2020-01-01 14:00:01", 1, 0],
        ]))["telnet"]
        np.testing.assert_array_equal(observed.rows, [0, 1, 2])
        np.testing.assert_array_equal(observed.features[:, FEATURES["telnet"].index("pair_prior_30s")], [0, 0, 2])

    def test_ack_history_links_services_and_keeps_reset_replies(self):
        observed = build(frame([
            ["client", "server", 42000, 8001, "2020-01-01 14:00:00", 0, 1],
            ["client", "server", 42001, 8002, "2020-01-01 14:00:01", 0, 1],
            ["client", "server", 42002, 8003, "2020-01-01 14:00:02", 1, 1],
            ["client", "server", 42003, 8004, "2020-01-01 14:00:03", 0, 1],
        ]))["ack"]
        np.testing.assert_array_equal(observed.rows, [0, 1, 3])
        np.testing.assert_array_equal(observed.features[:, FEATURES["ack"].index("pair_prior_30s")], [0, 1, 2])
        np.testing.assert_array_equal(observed.features[:, FEATURES["ack"].index("destination_ports_prior_30s")], [0, 1, 2])

    def test_horizontal_scan_counts_destinations_of_unanswered_probes(self):
        flows = frame([
            ["client", "first", 42000, 8001, "2020-01-01 14:00:00.100", 1, 0],
            ["client", "second", 42001, 8001, "2020-01-01 14:00:00.100", 1, 0],
            ["client", "first", 42002, 8001, "2020-01-01 14:00:00.200", 4, 0],
            ["client", "third", 42003, 8002, "2020-01-01 14:00:00.300", 1, 0],
            ["client", "fourth", 42004, 8002, "2020-01-01 14:00:00.400", 1, 0],
        ]).assign(**{"Total Length of Fwd Packet": 0, "Total Fwd Packet": [1, 1, 4, 1, 1],
                     "Total Bwd packets": [0, 0, 0, 0, 1]})
        observed = scan(flows, *completion_times(flows))
        np.testing.assert_array_equal(observed.rows, [0, 1, 2, 3])
        np.testing.assert_array_equal(observed.features[:, 0], [0, 0, 2, 0])

    def test_upload_checks_only_prior_long_flows_for_the_same_pair(self):
        flows = frame([
            ["client", "server", 42000, 8001, "2020-01-01 14:02:00", 1, 0],
            ["client", "server", 42001, 8001, "2020-01-01 14:00:00", 1, 0],
            ["client", "server", 42002, 8002, "2020-01-01 14:03:00", 1, 0],
        ]).assign(**{"Total Length of Bwd Packet": [0, 170, 0]})
        observed = upload(flows, *completion_times(flows), np.ones(3, dtype=bool))
        np.testing.assert_array_equal(observed.features, [[1, 1], [0, 0], [1, 0]])


if __name__ == "__main__":
    unittest.main()
