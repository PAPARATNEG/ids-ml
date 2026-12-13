import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import botnet_recording as recording


class BotnetRecordingTests(unittest.TestCase):
    def test_same_family_is_allowed_but_same_capture_is_rejected(self):
        rows = [{"capture": "01", "split": "development", "family": "X"},
                {"capture": "02", "split": "holdout", "family": "X"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(recording.load_plan(path)["holdout"], rows[1:])
            rows[1]["capture"] = "01"
            path.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique numeric ID"):
                recording.load_plan(path)

    def test_hard_normal_weights_are_out_of_recording_and_balanced(self):
        training_ids = ["01", "02", "03"]
        frames = {}
        for index, capture in enumerate(training_ids, start=1):
            x = pd.DataFrame(np.zeros((6, len(recording.robust.FEATURES))), columns=recording.robust.FEATURES)
            x["Dur"] = index * 10 + np.arange(6)
            x["target"] = [0, 0, 0, 0, 1, -1]
            frames[capture] = x
        trained_weights = {}

        def held_model(profile, ids, data, jobs):
            class Model:
                def predict_proba(self, x):
                    captures_scored = {f"{int(duration // 10):02}" for duration in x["Dur"]}
                    assert not captures_scored & set(ids)
                    positive = x["Dur"].to_numpy() / 100
                    return np.column_stack((1 - positive, positive))
            return {"model": Model()}

        class Final:
            def __init__(self, **kwargs):
                pass

            def fit(self, x, y, sample_weight):
                x = x.assign(target=y, weight=sample_weight, capture=x["Dur"] // 10)
                trained_weights.update(x.groupby(["capture", "target"])["weight"].sum().to_dict())
                for _, negatives in x[x["target"] == 0].groupby("capture"):
                    assert negatives.iloc[-1]["weight"] > negatives.iloc[0]["weight"]

        with patch.object(recording.robust, "fit", held_model), patch.object(recording, "LGBMClassifier", Final):
            recording.hard_normal_fit(training_ids, frames, jobs=1)
        self.assertEqual(len(trained_weights), 6)
        np.testing.assert_allclose(list(trained_weights.values()), 2.5)


if __name__ == "__main__":
    unittest.main()
