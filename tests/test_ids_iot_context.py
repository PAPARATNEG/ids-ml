import unittest

import numpy as np
import pandas as pd

from ids_botnet_context import FLOW_FIELDS
from ids_iot_context import DIRECTION_FIELDS, FEATURES, build, unapproved_modbus_clients


class IoTContextTest(unittest.TestCase):
    def test_reverse_flow_preserves_orientation_and_only_counts_completed_history(self):
        endpoints = pd.DataFrame([
            ["sensor", "broker", 41000, 1883, "2020-01-01 10:00:00", 6],
            ["broker", "sensor", 1883, 41001, "2020-01-01 10:00:00", 6],
            ["sensor", "broker", 41002, 1883, "2020-01-01 10:00:01", 6],
            ["sensor", "broker", 41003, 1883, "2020-01-01 09:59:59", 17],
            ["sensor", "broker", 502, 1883, "2020-01-01 09:59:59", 6],
            ["web-client", "https", 1883, 443, "2020-01-01 10:00:02", 6],
        ], columns=["Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp", "Protocol"])
        flows = endpoints.assign(**dict.fromkeys((*FLOW_FIELDS, *DIRECTION_FIELDS), 0))
        flows["Total Fwd Packet"] = [2, 1, 2, 2, 2, 2]
        flows["Total Bwd packets"] = [1, 2, 1, 1, 1, 1]
        flows["Total Length of Fwd Packet"] = [45, 80, 45, 45, 45, 45]
        flows["Total Length of Bwd Packet"] = [80, 45, 80, 80, 80, 80]
        flows["Fwd Packet Length Max"] = [30, 80, 30, 30, 30, 30]
        flows["Bwd Packet Length Max"] = [80, 30, 80, 80, 80, 80]

        branches = build(flows)
        mqtt = branches["mqtt"]
        np.testing.assert_array_equal(mqtt.rows, [0, 1, 2])
        np.testing.assert_array_equal(mqtt.features[0], mqtt.features[1])
        np.testing.assert_array_equal(mqtt.features[:, FEATURES.index("pair_prior_30s")], [0, 0, 2])
        self.assertEqual(len(branches["modbus"].rows), 0)

    def test_client_policy_requires_a_protected_server_and_client_data(self):
        endpoints = pd.DataFrame([
            ["approved", "controller", 41000, 502],
            ["controller", "unexpected", 502, 41001],
            ["unexpected", "controller", 41002, 502],
            ["unexpected", "other", 41003, 502],
        ], columns=["Src IP", "Dst IP", "Src Port", "Dst Port"])
        flows = endpoints.assign(**dict.fromkeys((*FLOW_FIELDS, *DIRECTION_FIELDS), 0),
                                 Protocol=6, Timestamp="2020-01-01 10:00:00")
        flows["Total Length of Fwd Packet"] = [12, 0, 0, 12]
        flows["Total Length of Bwd Packet"] = [0, 12, 0, 0]
        flags = unapproved_modbus_clients(endpoints, build(flows)["modbus"], {"controller": {"approved"}})
        np.testing.assert_array_equal(flags, [False, True, False, False])


if __name__ == "__main__":
    unittest.main()
