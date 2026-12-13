import unittest

import numpy as np
import pandas as pd

import botnet_context_policy as policy


class BotnetContextPolicyTests(unittest.TestCase):
    def test_previous_scores_are_causal_and_sender_scoped(self):
        frame = pd.DataFrame({"_source_code": [0, 0, 1, 0], "_completed_us": [0, 0, 1, 2],
                              "proto_tcp": [1, 0, 0, 0], "proto_udp": [0, 1, 1, 1]})
        raw = np.array([0.9, 0.1, 0.2, 0.3])
        prior, tcp = policy.peak_by_source(frame, raw, 60)
        np.testing.assert_array_equal(prior, [0.0, 0.0, 0.0, 0.9])
        np.testing.assert_array_equal(policy.contextual_scores("tcp_udp", raw, frame, prior, tcp),
                                      [0.9, 0.1, 0.2, 0.9])

    def test_protocol_thresholds_keep_calibration_false_alerts_in_budget(self):
        values = {"08": np.array([0.8, 0.1, 0.3, 0.9]), "12": np.array([0.7, 0.2, 0.6, 0.8])}
        labels = np.array([0, 0, 0, 1])
        protocols = np.array([0, 0, 1, 1])
        calibration = dict.fromkeys(values, (labels, protocols))
        for mode in ("global", "per_protocol"):
            cuts = policy.thresholds_for(calibration, values, mode)
            for capture in values:
                result = policy.measures("raw", 0, mode, capture, labels, protocols, values[capture], cuts,
                                         "calibration")
                self.assertEqual(result["false_alerts"], 0)
        self.assertGreater(cuts[2], 1.0)


if __name__ == "__main__":
    unittest.main()
