"""Воспроизводимая оценка моделей бинарной IDS на Python 3.11.

Обучение: train_models.py --input-dir prepared --output-dir runs/baseline
Оценка на отложенном тесте: train_models.py evaluate --run-dir runs/baseline
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

MODELS = ("logistic_regression", "random_forest", "lightgbm")
FORBIDDEN = {"label", "flow id", "src ip", "dst ip", "src port", "dst port",
             "timestamp", "id", "attempted category"}
PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib", "psutil",
            "matplotlib", "threadpoolctl")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False, default=str) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def header(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        names = next(csv.reader(stream), [])
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Empty or duplicate CSV header: {path}")
    return names


def validate_header(path, features, target):
    names = header(path)
    expected = set(features + [target])
    if set(names) != expected:
        raise ValueError(f"{path}: missing={sorted(expected - set(names))}; "
                         f"extra={sorted(set(names) - expected)}")


def get_schema(input_dir, target, expected_count):
    path = input_dir / "features.json"
    if path.exists():
        data = read_json(path)
        features = data if isinstance(data, list) else data.get("features", data.get("feature_columns"))
        if isinstance(data, dict) and data.get("target", target) != target:
            raise ValueError("features.json target differs from --target-column")
    else:
        features = [name for name in header(input_dir / "train.csv") if name != target]
    if not isinstance(features, list) or not all(isinstance(s, str) for s in features):
        raise ValueError("features.json must contain a list or a 'features' list")
    if len(features) != expected_count or len(set(features)) != len(features) or target in features:
        raise ValueError(f"Expected {expected_count} unique features excluding target")
    blocked = [name for name in features if name.strip().casefold() in FORBIDDEN]
    if blocked:
        raise ValueError(f"Identifier/label leakage columns are not allowed: {blocked}")
    return features


def load_split(path, features, target, limit=None, seed=42):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    validate_header(path, features, target)
    # Сначала читаем метку как float64, чтобы выявить дробные значения до преобразования в int.
    frame = pd.read_csv(path, dtype={**dict.fromkeys(features, "float32"), target: "float64"})
    if frame.empty or not frame[target].isin([0, 1]).all():
        raise ValueError(f"{path}: target must contain only 0 (BENIGN) and 1 (ATTACK)")
    x = np.ascontiguousarray(frame[features].to_numpy(dtype=np.float32))
    y = frame[target].to_numpy(dtype=np.int8)
    del frame
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite features (NaN/Inf or float32 overflow)")
    if len(np.unique(y)) != 2:
        raise ValueError(f"{path}: both target classes are required")
    source_rows = len(y)
    if limit is not None and limit < source_rows:
        x, _, y, _ = train_test_split(x, y, train_size=limit, stratify=y, random_state=seed)
        x = np.ascontiguousarray(x)
    info = {"source_rows": source_rows, "used_rows": len(y),
            "benign": int((y == 0).sum()), "attack": int((y == 1).sum()),
            "matrix_mib": x.nbytes / 2**20}
    return x, y, info


class RSSMonitor:
    """Измерить резидентную память отдельного процесса, включая память нативных библиотек."""
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.baseline = self.peak = self.process.memory_info().rss

    def sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)

    def loop(self):
        while not self.stop_event.wait(0.01):
            self.sample()

    def __enter__(self):
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.sample()
        self.stop_event.set()
        self.thread.join()
        self.after = self.process.memory_info().rss

    def results(self, prefix):
        return {f"{prefix}_rss_baseline_mib": self.baseline / 2**20,
                f"{prefix}_rss_peak_mib": self.peak / 2**20,
                f"{prefix}_rss_peak_delta_mib": (self.peak - self.baseline) / 2**20,
                f"{prefix}_rss_after_mib": self.after / 2**20}


def make_model(name, cfg):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from lightgbm import LGBMClassifier

    if name == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(
            solver="lbfgs", max_iter=cfg["lr_max_iter"], class_weight="balanced",
            random_state=cfg["seed"]))])
    if name == "random_forest":
        estimator = RandomForestClassifier(n_estimators=cfg["rf_trees"], max_depth=24,
            min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=cfg["jobs"], random_state=cfg["seed"])
    else:
        estimator = LGBMClassifier(n_estimators=cfg["lgbm_trees"], learning_rate=0.05,
            num_leaves=31, min_child_samples=20, reg_lambda=1.0, class_weight="balanced",
            n_jobs=cfg["jobs"], random_state=cfg["seed"], deterministic=True,
            force_col_wise=True, verbosity=-1, metric="average_precision")
    return Pipeline([("classifier", estimator)])


def probabilities(model, x, batch_size=65536):
    import numpy as np
    return np.concatenate([model.predict_proba(x[i:i + batch_size])[:, 1]
                           for i in range(0, len(x), batch_size)])


def threshold_for(y, scores, mode, fixed):
    import numpy as np
    from sklearn.metrics import precision_recall_curve
    if mode == "fixed":
        return fixed
    p, r, thresholds = precision_recall_curve(y, scores)
    f1 = np.divide(2 * p[:-1] * r[:-1], p[:-1] + r[:-1],
                   out=np.zeros_like(p[:-1]), where=(p[:-1] + r[:-1]) > 0)
    # При равных метриках выбираем больший порог.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def score_and_save(y, scores, threshold, directory, name):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
        recall_score, f1_score, average_precision_score, roc_auc_score, confusion_matrix,
        precision_recall_curve, auc, classification_report, ConfusionMatrixDisplay)

    prediction = (scores >= threshold).astype(np.int8)
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    precision, recall, thresholds = precision_recall_curve(y, scores)
    metrics = {"threshold": threshold, "rows": len(y),
        "accuracy": accuracy_score(y, prediction), "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "average_precision": average_precision_score(y, scores),
        "pr_auc_trapezoid": auc(recall, precision), "roc_auc": roc_auc_score(y, scores),
        "false_positive_rate": fp / (fp + tn), "false_negative_rate": fn / (fn + tp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"{name}_classification.json", classification_report(
        y, prediction, labels=[0, 1], target_names=["BENIGN", "ATTACK"], output_dict=True,
        zero_division=0))
    pd.DataFrame(matrix, index=["actual_benign", "actual_attack"],
                 columns=["pred_benign", "pred_attack"]).to_csv(directory / f"{name}_confusion.csv")
    pd.DataFrame({"precision": precision, "recall": recall,
                  "threshold": np.append(thresholds, np.nan)}).to_csv(
                      directory / f"{name}_pr_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["BENIGN", "ATTACK"]).plot(
        ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"{name}: threshold={threshold:.4g}")
    fig.tight_layout()
    fig.savefig(directory / f"{name}_confusion.png", dpi=140)
    plt.close(fig)
    return metrics


def benchmark(model, x, threshold, cfg):
    import numpy as np
    rng = np.random.default_rng(cfg["seed"])
    # Копирование и выбор строк выполняем до начала измерения.
    singles = [x[i:i + 1] for i in rng.integers(0, len(x), cfg["latency_repeats"])]
    batch = np.ascontiguousarray(x[rng.choice(len(x), min(cfg["batch_size"], len(x)), replace=False)])

    def measure(data):
        start = time.perf_counter_ns()
        result = model.predict_proba(data)[:, 1] >= threshold
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if len(result) != len(data):
            raise RuntimeError("Wrong prediction length")
        return elapsed

    for _ in range(10):
        measure(singles[0])
        measure(batch)
    one = np.array([measure(row) for row in singles])
    many = np.array([measure(batch) for _ in range(cfg["batch_repeats"])])
    return {"single_mean_ms": float(one.mean()), "single_p50_ms": float(np.median(one)),
        "single_p95_ms": float(np.percentile(one, 95)), "batch_rows": len(batch),
        "batch_mean_ms": float(many.mean()), "batch_p95_ms": float(np.percentile(many, 95)),
        "batch_us_per_flow": float(many.mean() * 1000 / len(batch)),
        "batch_flows_per_second": float(len(batch) * 1000 / many.mean())}


def attack_category_scores(path, y, scores, threshold, train_labels):
    import numpy as np
    import pandas as pd

    annotations = pd.read_csv(path, dtype={"label": "string"}, keep_default_na=False)
    expected_index = np.arange(len(y))
    if (list(annotations.columns) != ["row_index", "label", "target"]
            or not np.array_equal(annotations["row_index"].to_numpy(), expected_index)
            or not np.array_equal(annotations["target"].to_numpy(), y)
            or annotations["label"].str.strip().eq("").any()):
        raise ValueError(f"Test annotations do not align with test.csv: {path}")
    attack = y == 1
    frame = pd.DataFrame({"category": annotations.loc[attack, "label"],
                          "detected": scores[attack] >= threshold})
    category = frame.groupby("category", sort=True)["detected"].agg(
        attack_flows="size", detected_attacks="sum").reset_index()
    category["missed_attacks"] = category["attack_flows"] - category["detected_attacks"]
    category["recall"] = category["detected_attacks"] / category["attack_flows"]
    category["category_present_in_train"] = category["category"].isin(train_labels)
    return category


def worker(job):
    # Настраиваем число потоков нативных библиотек до импорта вычислительных модулей.
    cfg = job["config"]
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(cfg["jobs"])
    os.environ["MPLCONFIGDIR"] = str(Path(job["run_dir"]) / ".matplotlib")
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    run = Path(job["run_dir"])
    name = job["model"]
    features, target = job["features"], cfg["target_column"]
    with threadpool_limits(limits=cfg["jobs"]):
        if job["phase"] == "train":
            start = time.perf_counter()
            x_train, y_train, train_info = load_split(Path(job["input_dir"]) / "train.csv",
                features, target, cfg["max_train_rows"], cfg["seed"])
            x, y, split_info = load_split(Path(job["input_dir"]) / "valid.csv",
                features, target, cfg["max_valid_rows"], cfg["seed"])
            load_seconds = time.perf_counter() - start
            model = make_model(name, cfg)
            fit_args = {}
            if name == "lightgbm":
                import lightgbm as lgb
                fit_args = {"classifier__eval_set": [(x, y)],
                    "classifier__callbacks": [lgb.early_stopping(cfg["early_stopping"],
                        first_metric_only=True, verbose=False)]}
            gc.collect()
            with warnings.catch_warnings(record=True) as caught, RSSMonitor() as fit_memory:
                warnings.simplefilter("always")
                start = time.perf_counter()
                model.fit(x_train, y_train, **fit_args)
                fit_seconds = time.perf_counter() - start
            warning_text = list(dict.fromkeys(str(w.message) for w in caught))
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            scores = probabilities(model, x)
            threshold = threshold_for(y, scores, cfg["threshold_mode"], cfg["threshold"])
            bundle = {"format_version": 1, "model_name": name, "pipeline": model,
                "feature_columns": features, "target_column": target, "input_dtype": "float32",
                "threshold": threshold, "class_mapping": {0: "BENIGN", 1: "ATTACK"},
                "versions": {p: importlib.metadata.version(p) for p in PACKAGES}}
            model_path = run / "models" / f"{name}.joblib"
            start = time.perf_counter()
            joblib.dump(bundle, model_path, compress=3)
            save_seconds = time.perf_counter() - start
            # Проверяем сохранённый пайплайн, схему признаков, порог и прогнозы.
            restored = joblib.load(model_path)
            np.testing.assert_allclose(restored["pipeline"].predict_proba(x[:128]),
                                       model.predict_proba(x[:128]), rtol=1e-10, atol=1e-12)
            del restored
            estimator = model.named_steps["classifier"]
            importance = (estimator.coef_[0] if name == "logistic_regression"
                          else estimator.feature_importances_)
            pd.DataFrame({"feature": features, "value": importance}).sort_values(
                "value", key=lambda s: s.abs(), ascending=False).to_csv(
                    run / "reports" / f"{name}_feature_weights.csv", index=False)
            details = {"train": train_info, "valid": split_info, "load_seconds": load_seconds,
                "fit_seconds": fit_seconds, "save_seconds": save_seconds,
                "model_file_mib": model_path.stat().st_size / 2**20,
                "converged": converged, "warnings": warning_text,
                "iterations": int(np.max(estimator.n_iter_)) if name == "logistic_regression"
                              else int(getattr(estimator, "best_iteration_", 0)),
                "parameters": estimator.get_params(), **fit_memory.results("fit")}
            del x_train, y_train
            gc.collect()
            split = "valid"
        else:
            model_path = run / "models" / f"{name}.joblib"
            # Родительский процесс сверяет хеш модели до доступа к тестовой выборке.
            with RSSMonitor() as load_memory:
                start = time.perf_counter()
                bundle = joblib.load(model_path)
                model = bundle["pipeline"]
                model_load_seconds = time.perf_counter() - start
            if bundle["feature_columns"] != features:
                raise ValueError("Saved feature schema differs from manifest")
            threshold = bundle["threshold"]
            x, y, split_info = load_split(Path(job["input_dir"]) / "test.csv", features, target)
            scores = probabilities(model, x)
            split = "test"
            details = {"test": split_info, "model_load_seconds": model_load_seconds,
                       **load_memory.results("model_load")}
        metrics = score_and_save(y, scores, threshold, run / "reports" / split, name)
        with RSSMonitor() as predict_memory:
            latency = benchmark(model, x, threshold, cfg)
        if job.get("test_annotations"):
            categories = attack_category_scores(Path(job["test_annotations"]), y, scores,
                                                 threshold, job["train_labels"])
            categories.insert(0, "model", name)
            categories.to_csv(run / "reports" / "test" / f"{name}_by_attack.csv", index=False)
        row = {"model": name, "split": split, **metrics, **latency,
               **predict_memory.results("predict")}
        if split == "valid":
            row.update({key: value for key, value in details.items()
                        if isinstance(value, (int, float, bool))})
        else:
            row.update({"model_load_seconds": model_load_seconds,
                        **load_memory.results("model_load")})
        write_json(run / "reports" / split / f"{name}_metrics.json", {"summary": row, "details": details})
        print(json.dumps(row), flush=True)


def launch_worker(job):
    run = Path(job["run_dir"])
    stem = f"{job['phase']}_{job['model']}"
    path = run / "logs" / f"{stem}_job.json"
    write_json(path, job)
    print(f"Starting {job['phase']}: {job['model']} (log: logs/{stem}.log)", flush=True)
    with (run / "logs" / f"{stem}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_worker", str(path)],
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = (run / "logs" / f"{stem}.log").read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"{stem} failed (exit {result.returncode}):\n{tail}")
    split = "valid" if job["phase"] == "train" else "test"
    return read_json(run / "reports" / split / f"{job['model']}_metrics.json")["summary"]


def aggregate(run, rows, split):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(rows).sort_values(["f1", "average_precision"], ascending=False)
    frame.to_csv(run / ("results.csv" if split == "valid" else "test_results.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    for row in rows:
        curve = pd.read_csv(run / "reports" / split / f"{row['model']}_pr_curve.csv")
        ax.step(curve["recall"], curve["precision"], where="post",
                label=f"{row['model']} (AP={row['average_precision']:.5f})")
    ax.set(xlabel="Recall (ATTACK)", ylabel="Precision (ATTACK)", title=f"{split}: Precision-Recall")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(run / "reports" / f"{split}_precision_recall.png", dpi=160)
    plt.close(fig)
    lines = [f"# IDS benchmark: {split}", "", "Positive class: ATTACK (1).", "",
        "| Model | F1 | Precision | Recall | AP | PR-AUC (trap.) | Single p95, ms | Batch flows/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in frame.to_dict("records"):
        lines.append(f"| {row['model']} | {row['f1']:.6f} | {row['precision']:.6f} | "
            f"{row['recall']:.6f} | {row['average_precision']:.6f} | {row['pr_auc_trapezoid']:.6f} | "
            f"{row['single_p95_ms']:.4f} | {row['batch_flows_per_second']:.0f} |")
    if split == "valid":
        lines += ["", "| Model | Fit, s | Fit RSS peak, MiB | Fit RSS increase, MiB | Saved model, MiB | Converged |",
                  "|---|---:|---:|---:|---:|---|"]
        for row in rows:
            lines.append(f"| {row['model']} | {row['fit_seconds']:.2f} | {row['fit_rss_peak_mib']:.1f} | "
                f"{row['fit_rss_peak_delta_mib']:.1f} | {row['model_file_mib']:.3f} | {row['converged']} |")
    lines += ["", "Each model runs in a separate process. RSS is sampled every 10 ms; short peaks may be missed.",
        "RSS includes Python, libraries, data, and native allocations; RSS increase is not model-only RAM.",
        "Single latency and batch throughput include the saved pipeline, predict_proba, and thresholding.",
        "CSV parsing, packet capture, flow assembly, and feature calculation are excluded.",
        "Validation latency is measured in the training worker after releasing train arrays; allocator memory may remain.",
        "AP (average_precision_score) and trapezoidal PR-AUC are separate metrics.",
        "Models and thresholds are selected using validation only; holdout results must not be used for tuning.",
        "Check input_report.json for split rules and how overlaps were handled.",
        "Feature weights: LR coefficients refer to standardized inputs; RF uses impurity importance; LightGBM uses split counts."]
    (run / f"{split}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(frame[["model", "f1", "precision", "recall", "average_precision", "single_p95_ms"]].to_string(index=False), flush=True)
    return frame.to_dict("records")


def train(args):
    import psutil
    input_dir = args.input_dir.resolve()
    run = args.output_dir.resolve()
    if run.exists() and any(run.iterdir()):
        raise ValueError(f"Output directory is not empty; choose a new --output-dir: {run}")
    features = get_schema(input_dir, args.target_column, args.expected_features)
    # На этом этапе test.csv может отсутствовать и не требуется для расчёта или проверок.
    for split in ("train", "valid"):
        validate_header(input_dir / f"{split}.csv", features, args.target_column)
    for folder in ("models", "reports", "logs"):
        (run / folder).mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy()
    cfg["input_dir"], cfg["output_dir"] = str(input_dir), str(run)
    manifest = {"status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg, "features": features, "input_dir": str(input_dir),
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "logical_cpus": psutil.cpu_count(), "total_ram_mib": psutil.virtual_memory().total / 2**20,
        "versions": {p: importlib.metadata.version(p) for p in PACKAGES},
        "script_sha256": sha256(__file__),
        "inputs": {split: {"path": str(input_dir / f"{split}.csv"),
            "sha256": sha256(input_dir / f"{split}.csv")} for split in ("train", "valid")}}
    for filename in ("features.json", "report.json"):
        if (input_dir / filename).exists():
            write_json(run / f"input_{filename}", read_json(input_dir / filename))
    write_json(run / "manifest.json", manifest)
    rows = []
    try:
        for name in args.models:
            row = launch_worker({"phase": "train", "model": name, "config": cfg,
                "run_dir": str(run), "input_dir": str(input_dir), "features": features})
            rows.append(row)
            aggregate(run, rows, "valid")
        eligible = [r for r in rows if r["converged"]]
        if not eligible:
            raise RuntimeError("No converged models available for selection")
        winner = sorted(eligible, key=lambda r: (-r["f1"], -r["average_precision"], r["model"]))[0]
        selection = {"selected_model": winner["model"], "threshold": winner["threshold"],
            "rule": "Maximum validation F1 among converged models; ties: AP, then model name. No test access.",
            "threshold_mode": args.threshold_mode,
            "sampled_run": bool(args.max_train_rows or args.max_valid_rows),
            "model_sha256": {name: sha256(run / "models" / f"{name}.joblib") for name in args.models},
            "validation_f1": winner["f1"]}
        write_json(run / "selection.json", selection)
        manifest["status"] = "completed"
        print(f"Selected by validation F1: {winner['model']}. Test has not been opened.", flush=True)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(run / "manifest.json", manifest)


def evaluate(args):
    run = args.run_dir.resolve()
    manifest = read_json(run / "manifest.json")
    selection = read_json(run / "selection.json")
    if manifest["status"] != "completed":
        raise ValueError("Training run is incomplete")
    if selection["sampled_run"] and not args.allow_sampled_run:
        raise ValueError("Sampled training run: pass --allow-sampled-run for a diagnostic holdout check")
    if (run / "test_manifest.json").exists():
        raise ValueError("Holdout was already evaluated (or attempted); see test_manifest.json")
    input_dir = (args.input_dir or Path(manifest["input_dir"])).resolve()
    names = [name for name in MODELS if name in selection["model_sha256"]] if args.all_models else [selection["selected_model"]]
    # Фиксируем параметры и проверяем целостность модели до открытия test.csv.
    for name in names:
        if sha256(run / "models" / f"{name}.joblib") != selection["model_sha256"][name]:
            raise ValueError(f"Model changed after validation selection: {name}")
    info = {"status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": names, "selected_model_before_test": selection["selected_model"],
        "selection_sha256": sha256(run / "selection.json"), "input_dir": str(input_dir),
        "versions": {p: importlib.metadata.version(p) for p in PACKAGES}}
    if info["versions"] != manifest["versions"]:
        raise ValueError("Dependency versions differ from training; use the training environment")
    # Отсутствующий вход можно восстановить, сохранив право на однократное открытие теста.
    test_csv = input_dir / "test.csv"
    validate_header(test_csv, manifest["features"], manifest["config"]["target_column"])
    info["test_sha256"] = sha256(test_csv)
    copied_report = run / "input_report.json"
    report = read_json(copied_report) if copied_report.is_file() else {}
    annotation = report.get("test_annotations")
    worker_options = {}
    if annotation:
        annotation_path = input_dir / annotation["path"]
        annotation_hash = sha256(annotation_path)
        if annotation_hash != annotation["sha256"] or info["test_sha256"] != annotation["test_csv_sha256"]:
            raise ValueError("test.csv or test annotations changed after preprocessing")
        info["test_annotations_sha256"] = annotation_hash
        worker_options = {"test_annotations": str(annotation_path),
                          "train_labels": list(report["retained_labels_by_split"]["train"])}
    write_json(run / "test_manifest.json", info)
    try:
        rows = [launch_worker({"phase": "evaluate", "model": name,
            "config": manifest["config"], "run_dir": str(run), "input_dir": str(input_dir),
            "features": manifest["features"], **worker_options}) for name in names]
        aggregate(run, rows, "test")
        if annotation:
            import pandas as pd
            files = [run / "reports" / "test" / f"{name}_by_attack.csv" for name in names]
            pd.concat([pd.read_csv(file) for file in files], ignore_index=True).to_csv(
                run / "test_by_attack.csv", index=False)
        info["status"] = "completed"
    except BaseException as exc:
        info["status"], info["error"] = "failed", str(exc)
        raise
    finally:
        write_json(run / "test_manifest.json", info)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return value


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_worker":
        worker(read_json(argv[1]))
        return
    if argv and argv[0] == "evaluate":
        parser = argparse.ArgumentParser(description="Evaluate frozen IDS models on holdout test.csv once")
        parser.add_argument("--run-dir", type=Path, required=True)
        parser.add_argument("--input-dir", type=Path)
        parser.add_argument("--all-models", action="store_true", help="Report all frozen models; selection stays unchanged")
        parser.add_argument("--allow-sampled-run", action="store_true")
        evaluate(parser.parse_args(argv[1:]))
        return
    parser = argparse.ArgumentParser(description="Train LR, RF and LightGBM on train.csv; compare on valid.csv")
    parser.add_argument("--input-dir", type=Path, default=Path("prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--expected-features", type=positive_int, default=82)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                        help="Model names to train (default: all three)")
    parser.add_argument("--jobs", type=positive_int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--lr-max-iter", type=positive_int, default=1000)
    parser.add_argument("--rf-trees", type=positive_int, default=200)
    parser.add_argument("--lgbm-trees", type=positive_int, default=600)
    parser.add_argument("--early-stopping", type=positive_int, default=50)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threshold-mode", choices=["fixed", "valid-f1"], default="fixed")
    parser.add_argument("--max-train-rows", type=positive_int, help="Stratified diagnostic sample after reading whole CSV")
    parser.add_argument("--max-valid-rows", type=positive_int)
    parser.add_argument("--latency-repeats", type=positive_int, default=300)
    parser.add_argument("--batch-repeats", type=positive_int, default=30)
    parser.add_argument("--batch-size", type=positive_int, default=1024)
    args = parser.parse_args(argv)
    if len(args.models) != len(set(args.models)):
        parser.error("--models must not contain duplicates")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    train(args)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        if sys.argv[1:2] == ["_worker"]:
            traceback.print_exc()
        sys.exit(1)
