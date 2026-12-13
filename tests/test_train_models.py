"""Проверки схемы, целевой метки, изоляции выборок и инференса после сохранения."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_models as training


class InputSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.path = self.folder / "split.csv"
        self.features = ["a", "b"]

    def tearDown(self):
        self.temp.cleanup()

    def save(self, data):
        pd.DataFrame(data).to_csv(self.path, index=False)

    def test_feature_order_is_restored(self):
        self.save({"target": [0, 1], "b": [3, 4], "a": [1, 2]})
        x, y, info = training.load_split(self.path, self.features, "target")
        np.testing.assert_array_equal(x, [[1, 3], [2, 4]])
        self.assertEqual(info["attack"], 1)

    def test_fractional_target_is_rejected_before_integer_conversion(self):
        self.save({"a": [1, 2], "b": [3, 4], "target": [0, 0.9]})
        with self.assertRaisesRegex(ValueError, "target"):
            training.load_split(self.path, self.features, "target")

    def test_nonfinite_inputs_are_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                self.save({"a": [1, value], "b": [3, 4], "target": [0, 1]})
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    training.load_split(self.path, self.features, "target")

    def test_single_class_is_rejected(self):
        self.save({"a": [1, 2], "b": [3, 4], "target": [0, 0]})
        with self.assertRaisesRegex(ValueError, "both target classes"):
            training.load_split(self.path, self.features, "target")

    def test_unexpected_columns_and_duplicate_headers_are_rejected(self):
        self.save({"a": [1, 2], "b": [3, 4], "Label": [0, 1], "target": [0, 1]})
        with self.assertRaisesRegex(ValueError, "extra"):
            training.load_split(self.path, self.features, "target")
        self.path.write_text("a,a,target\n1,2,0\n3,4,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            training.load_split(self.path, self.features, "target")

    def test_leakage_fields_are_blocked(self):
        training.write_json(self.folder / "features.json", {"features": ["a", "Label"]})
        with self.assertRaisesRegex(ValueError, "leakage"):
            training.get_schema(self.folder, "target", 2)

    def test_diagnostic_sampling_is_stratified_and_repeatable(self):
        self.save({"a": np.arange(100), "b": np.arange(100), "target": [0] * 80 + [1] * 20})
        first = training.load_split(self.path, self.features, "target", 20, 42)
        second = training.load_split(self.path, self.features, "target", 20, 42)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[2]["attack"], 4)

    def test_validation_threshold_maximizes_f1(self):
        y = np.array([0, 1, 0, 1, 1])
        scores = np.array([0.1, 0.3, 0.35, 0.7, 0.9])
        threshold = training.threshold_for(y, scores, "valid-f1", 0.5)
        best = max(f1_score(y, scores >= t) for t in scores)
        self.assertAlmostEqual(f1_score(y, scores >= threshold), best)


class EndToEndTests(unittest.TestCase):
    def test_three_models_persisted_scaler_is_train_only_and_test_is_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, run = root / "prepared", root / "run"
            source.mkdir()
            features = [f"f{i:02}" for i in range(82)]
            x, y = make_classification(n_samples=1100, n_features=82, n_informative=12,
                n_redundant=4, weights=[0.8, 0.2], random_state=5)
            x = x.astype("float32")
            training.write_json(source / "features.json", {"features": features, "target": "target"})
            boundaries = {"train": (0, 700), "valid": (700, 900), "test": (900, 1100)}
            for name, (start, end) in boundaries.items():
                frame = pd.DataFrame(x[start:end], columns=features)
                frame["target"] = y[start:end]
                # Проверяем независимость схемы инференса от порядка столбцов в CSV валидации.
                if name == "valid":
                    frame = frame[list(reversed(frame.columns))]
                frame.to_csv(source / f"{name}.csv", index=False)
            good_test = (source / "test.csv").read_bytes()
            # Обучение должно пройти даже при нечитаемой схеме теста, поскольку тест ещё не открывается.
            (source / "test.csv").write_text("DO NOT READ HOLDOUT\n", encoding="utf-8")
            script = Path(training.__file__).resolve()
            command = [sys.executable, str(script), "--input-dir", str(source), "--output-dir", str(run),
                "--jobs", "1", "--rf-trees", "12", "--lgbm-trees", "25", "--early-stopping", "5",
                "--lr-max-iter", "300", "--latency-repeats", "8", "--batch-repeats", "3",
                "--threshold-mode", "valid-f1"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            table = pd.read_csv(run / "results.csv")
            self.assertEqual(set(table["model"]), set(training.MODELS))
            selection_before = (run / "selection.json").read_bytes()
            for name in training.MODELS:
                bundle = joblib.load(run / "models" / f"{name}.joblib")
                self.assertEqual(bundle["feature_columns"], features)
                row = table.set_index("model").loc[name]
                scores = bundle["pipeline"].predict_proba(x[700:900])[:, 1]
                self.assertAlmostEqual(f1_score(y[700:900], scores >= bundle["threshold"]), row["f1"])
                if name == "logistic_regression":
                    np.testing.assert_allclose(bundle["pipeline"].named_steps["scaler"].mean_,
                                               x[:700].astype("float64").mean(axis=0), atol=1e-7)
                self.assertTrue((run / "reports" / "valid" / f"{name}_confusion.png").exists())
            (source / "test.csv").write_bytes(good_test)
            result = subprocess.run([sys.executable, str(script), "evaluate", "--run-dir", str(run),
                                     "--all-models"], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((run / "selection.json").read_bytes(), selection_before)
            self.assertEqual(len(pd.read_csv(run / "test_results.csv")), 3)
            self.assertEqual(training.read_json(run / "test_manifest.json")["status"], "completed")
            # Повторное открытие теста блокируется, чтобы исключить подгонку по тестовой выборке.
            result = subprocess.run([sys.executable, str(script), "evaluate", "--run-dir", str(run)],
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already evaluated", result.stderr)


if __name__ == "__main__":
    unittest.main()
