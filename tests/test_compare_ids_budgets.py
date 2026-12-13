import unittest

import numpy as np

from compare_ids_budgets import Mode, alerts, cutoff_for_normals, fit_policy


class TestDailyBudget(unittest.TestCase):
    def test_tied_web_counts_at_budget_boundary_are_all_excluded(self):
        normal = np.full(1_000, np.nan, dtype=np.float32)
        normal[:2] = 100
        cutoff = cutoff_for_normals(normal, 0.001)
        self.assertGreater(cutoff, 100)
        self.assertEqual(int((normal.astype(np.float64) >= cutoff).sum()), 0)

    def test_mix_uses_worst_web_reference_and_caps_combined_alerts(self):
        general = np.zeros(2_000)
        general[0] = 0.95
        validation = np.zeros(2_000)
        validation[1] = 30
        additional = np.zeros(2_000)
        additional[:2] = (70, 50)
        mode = Mode(web_window=60, web_budget=0.0005, general_budget=0.0005)
        policy, audit = fit_policy(mode, {"validation": {(60, None): validation}, "another": {(60, None): additional}},
                                   "validation", general, 0.5)
        self.assertEqual(policy.web_count, 51)
        self.assertEqual(audit["validation_combined_fp"], 1)
        self.assertEqual(audit["by_web_reference"]["another"]["web_fp"], 1)

    def test_web_only_keeps_general_scores_from_turning_into_alerts(self):
        general = np.array([0.0, 0.99])
        history = {(60, 80): np.zeros(2)}
        policy, _ = fit_policy(Mode(web_window=60, web_port=80), {"validation": history}, "validation", general, 0.5)
        values = {(60, 80): np.array([1.0, np.nan]), (60, None): np.array([1.0, 100.0])}
        np.testing.assert_array_equal(alerts(policy, general, values), [True, False])


if __name__ == "__main__":
    unittest.main()
