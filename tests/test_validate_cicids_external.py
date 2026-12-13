import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from cic_cross_dataset import CORE_2017
from cicids_context import RATE_FIELDS
from cicids_transfer_shared import chunks
from replay_ids import Replay
from train_models import sha256
from validate_cicids_external import audit_capture, inspect_input


class TestExternalValidation(unittest.TestCase):
    def test_digest_of_archived_recording_survives_rename(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "renamed.csv"
            path.write_text("Label,Timestamp\nBENIGN,2026-01-01\n", encoding="utf-8")
            policy = {"required_columns": ["Label", "Timestamp"], "archived_input_sha256": [sha256(path)]}
            record = inspect_input(path, policy, {})
        self.assertEqual(record["status"], "archived_input")

    def test_zip_schema_lists_unavailable_fields_separately_from_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flows.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("flows.csv", "Flow Byts/s,Label\n5,BENIGN\n")
            policy = {"required_columns": ["Flow Bytes/s", "Total TCP Flow Time", "Label"],
                      "archived_input_sha256": []}
            record = inspect_input(path, policy, {"Total TCP Flow Time": 3})
        self.assertEqual(record["status"], "incompatible_schema")
        self.assertEqual(record["possible_aliases"], {"Flow Bytes/s": "Flow Byts/s"})
        self.assertEqual(record["model_splits_using_absent_fields"], {"Total TCP Flow Time": 3})

    def test_audit_counts_days_separately_and_preserves_known_misses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recording.csv"
            pd.DataFrame({"Timestamp": ["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-02"],
                          "Label": ["BENIGN", "BENIGN", "Portscan", "Portscan"]}).to_csv(path, index=False)
            replay = Replay(np.array([True, True, True, False]),
                            {"general": np.array([False, True, True, False])}, pd.DataFrame(), {})
            daily, categories, audit = audit_capture(path, replay)
        self.assertEqual([row["within_limit"] for row in daily], [True, False])
        self.assertEqual(categories, [{"category": "Portscan", "attack": 2, "detected": 1, "missed": 1}])
        self.assertEqual(audit["known_unscored"], 1)

    def test_numeric_schema_checks_packets_and_payload_rates_against_matching_columns(self):
        fields = [*CORE_2017, *RATE_FIELDS]
        row = dict(zip(fields, (6, 1_000_000, 2, 1, 100, 40, 140, 3)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.csv"
            pd.DataFrame([{**row, "Label": "BENIGN", "Dst Port": 80}]).to_csv(path, index=False)
            stats = Counter()
            self.assertEqual(len(list(chunks(path, "2017", fields, 100, stats))), 1)
        self.assertEqual(stats["packet_rate_agreed"], 1)
        self.assertEqual(stats["payload_rate_agreed"], 1)


if __name__ == "__main__":
    unittest.main()
