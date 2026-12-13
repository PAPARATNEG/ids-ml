"""Настроить и проверить пассивные HTTP-правила для сохранённой гибридной IDS."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import ids_http_context as web
from cicids_all_days import counts
from cicids_coverage import ATTACK_TARGET, DAILY_LIMIT
from replay_cicids_coverage import replay_capture
from replay_ids import metrics, read_labels
from train_models import probabilities, read_json, sha256, write_json
from validate_cicids_external import freeze

HTTP_TARGETS = ("HTTP flood", "DoS Hulk", "DoS GoldenEye", "DoS Slowhttptest", "DoS Slowloris", "DDoS")
RULE_FEATURES = ("server_prior_30s", "server_shape_prior_30s")
GENERAL_BUDGET = 0.00035


@dataclass
class Observed:
    web: web.WebFlows
    labels: np.ndarray
    known: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    original_available: np.ndarray
    available: np.ndarray
    rules: np.ndarray
    general_scores: np.ndarray
    rule_flags: dict[str, np.ndarray]


def load_capture(path, bundle, mode, chunksize, with_labels=True):
    features = web.read(path)
    if with_labels:
        names, known, y = read_labels(path, "cicids2017", features.input_rows)
        labels = names.fillna("").to_numpy()
        known &= labels != "NeedManualLabel"
    else:
        labels = np.full(features.input_rows, "", dtype=object)
        known = np.zeros(features.input_rows, dtype=bool)
        y = np.zeros(features.input_rows, dtype=np.int8)
    replay = replay_capture(path, mode, {bundle["fold"]: bundle}, chunksize, historical=False)
    frame = pd.read_csv(path, usecols=["Timestamp"], dtype="string", low_memory=False)
    dates = pd.to_datetime(frame.Timestamp, format="mixed", errors="coerce").to_numpy(dtype="datetime64[D]")
    available = replay.available.copy()
    available[features.rows] = True
    rule_flags = {name: flag for name, flag in replay.decisions.items() if name != "general"}
    rules = np.logical_or.reduce(list(rule_flags.values()))
    scores = np.full(features.input_rows, -np.inf)
    selected = replay.alerts[replay.alerts.general_alert]
    scores[selected.row_index.to_numpy(dtype=np.int64)] = selected.general_score.to_numpy(dtype=np.float64)
    return Observed(features, labels, known, y, dates, replay.available, available, rules, scores, rule_flags)


def fit_models(paths, cap):
    rng = np.random.default_rng(42)
    x, y, weight, inventory = [], [], [], {}
    for path in paths:
        rows = web.read(path)
        labels, known, target = read_labels(path, "cicids2017", rows.input_rows)
        labels = labels.fillna("").to_numpy()[rows.rows]
        info = {}
        for value, select in ((0, known[rows.rows] & (target[rows.rows] == 0)),
                              (1, np.isin(labels, HTTP_TARGETS))):
            eligible = np.flatnonzero(select)
            chosen = rng.choice(eligible, min(cap, len(eligible)), replace=False)
            info[str(value)] = int(len(chosen))
            if len(chosen):
                x.append(rows.features[chosen])
                y.append(np.full(len(chosen), value, dtype=np.int8))
                weight.append(np.full(len(chosen), cap / len(chosen), dtype=np.float64))
        inventory[path.stem] = info
    matrix, target, weights = map(np.concatenate, (x, y, weight))
    if len(np.unique(target)) != 2:
        raise ValueError("Training requires labeled benign web flows and HTTP attacks")
    return matrix, target, weights, inventory


def cutoff(scores, allowance, minimum):
    active = scores[scores >= minimum]
    if len(active) <= allowance:
        return minimum
    boundary = np.partition(active, len(active) - allowance - 1)[len(active) - allowance - 1]
    return float(np.nextafter(np.float64(boundary), np.inf))


def normals_by_day(observed):
    known = observed.known & observed.available & (observed.y == 0)
    if np.isnat(observed.dates[known]).any():
        raise ValueError("A labeled benign flow has no valid capture date")
    for day in np.unique(observed.dates[known]):
        yield day, known & (observed.dates == day)


def web_scores(observed, models):
    output = {}
    for name in (*RULE_FEATURES, *models):
        score = np.full(observed.web.input_rows, -np.inf)
        if len(observed.web.rows):
            values = observed.web.features
            if name in models:
                model, columns = models[name]
                score[observed.web.rows] = probabilities(model, values[:, columns])
            else:
                score[observed.web.rows] = values[:, web.FEATURES.index(name)]
        output[name] = score
    return output


def calibrate(references, default_general, models):
    general = default_general
    for _, capture in references:
        for _, normal in normals_by_day(capture):
            tolerance = int(normal.sum() * GENERAL_BUDGET)
            general = max(general, cutoff(capture.general_scores[normal & ~capture.rules], tolerance, default_general))
    extra = {name: 1.0 if name in RULE_FEATURES else 0.0 for name in (*RULE_FEATURES, *models)}
    for _, capture in references:
        base = capture.rules | (capture.general_scores >= general)
        extras = web_scores(capture, models)
        for _, normal in normals_by_day(capture):
            remaining = max(0, int(normal.sum() * DAILY_LIMIT) - int((normal & base).sum()))
            for name, score in extras.items():
                minimum = 1.0 if name in RULE_FEATURES else 0.0
                extra[name] = max(extra[name], cutoff(score[normal & ~base], remaining, minimum))
    return general, extra


def summarize_rows(role, path, capture, decisions):
    summaries, per_day, categories = [], [], []
    for name, flags in decisions.items():
        available = capture.original_available if name == "baseline" else capture.available
        measured = capture.known & (available | (capture.y == 1))
        prediction = flags & available
        head = {"role": role, "capture": path.stem, "variant": name}
        summaries.append({**head, "input_rows": len(available), "labeled_rows": int(capture.known.sum()),
                          "known_unscored_benign": int((capture.known & ~available & (capture.y == 0)).sum()),
                          "known_unscored_attack": int((capture.known & ~available & (capture.y == 1)).sum()),
                          **metrics(counts(capture.y[measured], prediction[measured]))})
        for day, normal in normals_by_day(capture):
            tested = normal & available
            total, alerts = int(tested.sum()), int((tested & prediction).sum())
            if total:
                per_day.append({**head, "day": str(day), "normal": total, "false_alerts": alerts,
                                "false_positive_rate": alerts / total, "within_limit": alerts <= int(DAILY_LIMIT * total)})
        attack = measured & (capture.y == 1)
        for kind in np.unique(capture.labels[attack]):
            rows = attack & (capture.labels == kind)
            total, detected = int(rows.sum()), int((rows & prediction).sum())
            categories.append({**head, "category": kind, "attack": total, "detected": detected,
                               "recall": detected / total, "meets_target": detected / total >= ATTACK_TARGET})
    return summaries, per_day, categories


def run(args):
    saved = read_json(args.base_model.parent / "manifest.json")
    if saved["status"] != "completed" or saved["model_sha256"] != sha256(args.base_model):
        raise ValueError("Expected the completed, hash-verified base model")
    policy, _ = freeze(args.coverage_run, 0)
    bundle = joblib.load(args.base_model)
    if bundle["feature_columns"][0:82] != bundle["flow_columns"] or bundle["fold"] != policy["fold"]:
        raise ValueError("Incompatible base feature order or fold")
    paths = {role: [(args.split.parent / value).resolve() for value in entries]
             for role, entries in read_json(args.split).items()}
    sources = {path: sha256(path) for group in paths.values() for path in group}
    if len(sources) != sum(map(len, paths.values())) or len(set(sources.values())) != len(sources):
        raise ValueError("Training, calibration and control require distinct captures")
    print("Reading HTTP training captures", flush=True)
    matrix, y, weights, sample = fit_models(paths["train"], args.cap)
    models = {}
    for name, columns in (("http_history", slice(8, None)), ("http_flow_and_history", slice(None))):
        model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=15, min_child_samples=40,
                                  reg_lambda=2, deterministic=True, force_col_wise=True, n_jobs=args.jobs,
                                  random_state=42, verbosity=-1)
        model.fit(matrix[:, columns], y, sample_weight=weights)
        models[name] = (model, columns)
    mode = policy["mode"]
    default_general = bundle["thresholds"][mode.removeprefix("hybrid_ml_")]
    calibration = []
    for path in paths["calibrate"]:
        print(f"Calibrating on {path.stem}", flush=True)
        calibration.append((path, load_capture(path, bundle, mode, args.chunksize)))
    if not any((capture.known & capture.available & (capture.y == 0)).any() for _, capture in calibration):
        raise ValueError("Calibration requires scored ordinary traffic")
    general, extra = calibrate(calibration, default_general, models)
    artifact = args.output_dir / "http_models.joblib"
    joblib.dump({"models": models, "thresholds": extra, "general_threshold": general,
                 "features": web.FEATURES, "base_model_sha256": saved["model_sha256"]}, artifact, compress=3)
    manifest = {"status": "frozen", "sources": {str(path): digest for path, digest in sources.items()}, "split": paths,
                "sample": sample, "general_threshold": general, "http_thresholds": extra,
                "model_sha256": sha256(artifact), "base_model_sha256": saved["model_sha256"],
                "feature_script_sha256": sha256(web.__file__), "script_sha256": sha256(__file__)}
    write_json(args.output_dir / "manifest.json", manifest)
    groups = {"calibrate": calibration,
              "control": ((path, load_capture(path, bundle, mode, args.chunksize)) for path in paths["control"])}
    rows, daily, categories = [], [], []
    for role, captures in groups.items():
        for path, capture in captures:
            print(f"Comparing variants on {path.stem} ({role})", flush=True)
            reference = capture.rules | (capture.general_scores >= default_general)
            base = capture.rules | (capture.general_scores >= general)
            decisions = {"baseline": reference, "recalibrated_base": base}
            for name, score in web_scores(capture, models).items():
                decisions[name] = base | (score >= extra[name])
            summary, days, types = summarize_rows(role, path, capture, decisions)
            rows.extend(summary)
            daily.extend(days)
            categories.extend(types)
    if any(sha256(path) != digest for path, digest in sources.items()):
        raise ValueError("An input changed during evaluation")
    report = pd.DataFrame(rows)
    report.to_csv(args.output_dir / "metrics_by_capture.csv", index=False)
    pd.DataFrame(daily).to_csv(args.output_dir / "metrics_by_day.csv", index=False)
    pd.DataFrame(categories).to_csv(args.output_dir / "metrics_by_type.csv", index=False)
    manifest["status"] = "completed"
    write_json(args.output_dir / "manifest.json", manifest)
    print(report.loc[report.role == "control", ["capture", "variant", "normal", "fp", "attack", "tp", "recall"]]
          .to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("coverage-run", "base-model", "split", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--cap", type=int, default=35_000)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize, args.cap) < 1:
        parser.error("Require positive resource limits")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
