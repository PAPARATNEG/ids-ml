import unittest

import pandas as pd

from ids_botnet_services import failure_bursts, service_context
from ids_ipv6_dns import repeated
from ids_windows_profile import tcp_rows


def query(seconds, client, port, name=b"example.test"):
    return (client, port, b"resolver", 53, seconds * 1_000_000), name, "1"


class QualityProfileTest(unittest.TestCase):
    def test_service_context_requires_both_recent_signals_from_the_same_source(self):
        rows = []

        def flow(second, source, destination, port, proto, back_packets, back_bytes):
            rows.append({"Timestamp": f"2026-01-01 00:01:{second:02d}", "Src IP": source,
                         "Dst IP": destination, "Protocol": proto, "Dst Port": port, "Flow Duration": 0,
                         "Total Fwd Packet": 1, "Total Bwd packets": back_packets,
                         "Total Length of Fwd Packet": 0, "Total Length of Bwd Packet": back_bytes,
                         "SYN Flag Count": 1})

        flow(0, "one", "web", 80, 6, 2, 500)
        for i in range(17):
            flow(1 + i, "one", f"mail-{i}", 25, 6, 1, 50)
            flow(1 + i, "one", f"other-{i}", 428, 6, 0, 0)
            flow(1 + i, "two", f"mail-{i}", 25, 6, 1, 50)
        flow(17, "one", "web", 80, 6, 2, 500)
        flow(18, "one", "dns", 53, 17, 1, 80)
        flow(18, "two", "dns", 53, 17, 1, 80)
        self.assertEqual(service_context(pd.DataFrame(rows)).tolist(), [53])

    def test_ipv4_dns_bursts_require_distinct_prior_failures(self):
        def response(second, port, zone, client="one"):
            return second * 1_000_000, (client, port, "resolver", 53, second * 1_000_000), zone

        first = response(0, 7000, "first.example")
        second = response(1, 7001, "second.example")
        simultaneous = response(1, 7002, "third.example")
        third = response(2, 7003, "fourth.example")
        other_client = response(2, 7004, "fifth.example", "two")
        expired = response(20, 7005, "sixth.example")
        rows = [first, first, second, simultaneous, third, other_client, expired]
        self.assertEqual(failure_bursts(rows, seconds=10, minimum=2), {third[1]})

    def test_dns_history_does_not_count_retries_or_other_clients(self):
        calls = [query(0, b"one", 8000), query(1, b"one", 8000), query(2, b"two", 8001),
                 query(3, b"one", 8002), query(4, b"one", 8003)]
        self.assertEqual(list(repeated(calls, seconds=10, minimum=2)), [calls[4][0]])

    def test_dns_history_expires_across_queries(self):
        calls = [query(0, b"one", 8000), query(11, b"one", 8001, b"other.test"),
                 query(12, b"one", 8002)]
        self.assertEqual(list(repeated(calls, seconds=10, minimum=1)), [])

    def test_windows_profile_is_limited_to_ipv4_tcp(self):
        frame = pd.DataFrame({"Protocol": [6, 6, 17, 6],
                              "Src IP": ["192.0.2.1", "2001:db8::1", "192.0.2.1", None],
                              "Dst IP": ["198.51.100.1"] * 4})
        self.assertEqual(tcp_rows(frame).tolist(), [True, False, False, False])
