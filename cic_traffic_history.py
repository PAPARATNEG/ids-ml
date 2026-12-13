"""Сравнить признаки потока и историю сервиса при переносе детектора DDoS/Hulk между захватами CIC."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from botnet_experiment import threshold_for_fpr
from cic_cross_dataset import CORE_2017, FEATURES, core_features, header_mapping, normalize_label
from cicids_all_days import counts, rates
from train_models import read_json, sha256, write_json

WINDOWS = (1, 5, 30, 120)
HISTORY = tuple(f"{kind}_{window}s" for kind in ("network", "service", "shape") for window in WINDOWS)
RELATIVE = ("network_burst", "service_burst", "shape_burst", "service_share_5s", "shape_share_5s",
            "shape_share_30s", "shape_rate_5s")
PROFILES = {"flow": FEATURES, "flow_relative": FEATURES + RELATIVE, "flow_history": FEATURES + HISTORY + RELATIVE}
CAPTURES = (
    ("2017_mon", 2017, "monday.csv", "normal"),
    ("2017_hulk", 2017, "wednesday.csv", "hulk"),
    ("2017_ddos", 2017, "friday.csv", "ddos"),
    ("2018_benign", 2018, "cse2018_benign_2018-02-15.csv", "normal"),
    ("2018_hulk", 2018, "cse2018_hulk_2018-02-16.csv", "hulk"),
    ("2018_ddos", 2018, "cse2018_ddos_2018-02-20.csv", "ddos"),
)
VALIDATION = ("2017_mon", "2018_benign")


@dataclass
class Capture:
    features: pd.DataFrame
    y: np.ndarray
    hashes: dict


def earlier_counts(seconds, groups, query, windows=WINDOWS):
    """Посчитать завершённые потоки в интервале [completion-window, completion) с точностью до секунды."""
    output = np.zeros((len(query), len(windows)), dtype=np.float32)
    row_out = np.full(len(seconds), -1, dtype=np.int32)
    row_out[query] = np.arange(len(query), dtype=np.int32)
    ordering = np.lexsort((seconds, groups))
    sorted_groups = groups[ordering]
    boundaries = np.r_[0, np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1, len(ordering)]
    sorted_seconds = seconds[ordering]
    sorted_out = row_out[ordering]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi - lo < 2:
            continue
        requested = sorted_out[lo:hi] >= 0
        if not requested.any():
            continue
        times = sorted_seconds[lo:hi]
        query_times = times[requested]
        destination = sorted_out[lo:hi][requested]
        right = np.searchsorted(times, query_times, side="left")
        for i, duration in enumerate(windows):
            left = np.searchsorted(times, query_times - duration, side="left")
            output[destination, i] = right - left
    return output


def shape_and_service(raw, ports):
    protocol = raw[:, 0].astype(np.int64)
    port = ports.astype(np.int64)
    service = (protocol << 17) | port
    packets = raw[:, 2] + raw[:, 3]
    payload = raw[:, 4] + raw[:, 5]
    packet_bin = np.floor(np.log2(1 + packets)).astype(np.int64)
    byte_bin = np.floor(np.log2(1 + payload)).astype(np.int64)
    shape = (service << 12) | (packet_bin << 6) | byte_bin
    return service, shape


def relative_features(network, service, shape):
    def burst(history):
        return (history[:, 1] / 5 + 0.1) / ((history[:, 3] - history[:, 1]) / 115 + 0.1)

    return np.column_stack((burst(network), burst(service), burst(shape),
                            service[:, 1] / np.maximum(1, network[:, 1]),
                            shape[:, 1] / np.maximum(1, service[:, 1]),
                            shape[:, 2] / np.maximum(1, service[:, 2]), shape[:, 1] / 5))


def capture_frame(path, year, attack, schema, chunksize):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = next(csv.reader(stream))
    if year == 2018:
        mapping, _ = header_mapping(schema, path)
    else:
        mapping = dict(zip(schema, schema))
    common = [mapping[name] for name in CORE_2017]
    usecols = [*common, "Dst Port", "Label", "Timestamp"]
    if not set(usecols) <= set(headers):
        raise ValueError(f"Incomplete history schema: {path.name}")
    if year == 2017:
        usecols.extend(("Flow Bytes/s", "Flow Packets/s"))
    attributes, event_seconds, ports, y_groups = [], [], [], []
    audit = Counter()
    for frame in pd.read_csv(path, usecols=usecols, dtype={"Label": "string", "Timestamp": "string"},
                             chunksize=chunksize, low_memory=False):
        audit["raw_rows"] += len(frame)
        original_time = pd.to_datetime(frame["Timestamp"], format="mixed", dayfirst=year == 2018,
                                       errors="coerce")
        numeric = frame[[*common, "Dst Port"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        raw = numeric[:, :-1]
        usable = (original_time.notna().to_numpy() & np.isfinite(raw).all(axis=1)
                  & (raw >= 0).all(axis=1) & (raw <= 1e15).all(axis=1) & (raw[:, 0] <= 255))
        # Применяем те же требования к конечным скоростям, что и при оценке CICIDS2017.
        if year == 2017:
            rates_raw = frame[["Flow Bytes/s", "Flow Packets/s"]].apply(pd.to_numeric, errors="coerce").to_numpy(
                dtype=np.float64)
            usable &= np.isfinite(rates_raw).all(axis=1)
        raw = raw[usable]
        started = original_time.to_numpy(dtype="datetime64[us]").view(np.int64)[usable]
        completed = (started + np.rint(raw[:, 1]).astype(np.int64)) // 1_000_000
        dst = numeric[usable, -1]
        valid_port = np.isfinite(dst) & (dst >= 0) & (dst <= 65535) & (dst == np.floor(dst))
        port = np.where(valid_port, dst, 65536).astype(np.int32)
        labels = normalize_label(frame["Label"].iloc[np.flatnonzero(usable)])
        audit["context_rows"] += len(raw)
        audit["missing_or_invalid_port"] += int((~valid_port).sum())
        target = (labels == attack) & (attack != "normal")
        if year == 2018 and attack == "ddos":
            other_protocol = target & (raw[:, 0] != 6)
            audit["ddos_non_tcp_rows_excluded_from_evaluation"] += int(other_protocol.sum())
            target &= ~other_protocol
        y = np.select((target, labels == "normal"), (1, 0), default=-1).astype(np.int8)
        attributes.append(raw.astype(np.float32))
        event_seconds.append(completed)
        ports.append(port)
        y_groups.append(y)
    raw, seconds, port, target = map(np.concatenate, (attributes, event_seconds, ports, y_groups))
    del attributes, event_seconds, ports, y_groups
    query = np.flatnonzero(target >= 0)
    if not len(query):
        raise ValueError(f"No usable labeled rows: {path}")
    service, shape = shape_and_service(raw, port)
    network_history = earlier_counts(seconds, np.zeros(len(seconds), dtype=np.int8), query)
    service_history = earlier_counts(seconds, service, query)
    shape_history = earlier_counts(seconds, shape, query)
    result = pd.DataFrame(np.column_stack((core_features(raw[query]), network_history, service_history,
                shape_history, relative_features(network_history, service_history, shape_history))),
                columns=FEATURES + HISTORY + RELATIVE, copy=False)
    y = target[query]
    audit = {**dict(audit), "normal": int((y == 0).sum()), "attack": int((y == 1).sum()),
             "excluded_context_rows": int(audit["raw_rows"] - audit["context_rows"]),
             "sha256": sha256(path)}
    return Capture(result, y, audit)


def train_frame(captures, keys, cap):
    x, y = [], []
    for i, key in enumerate(keys):
        capture = captures[key]
        rng = np.random.default_rng(42 + i)
        for label in (0, 1):
            subset = np.flatnonzero(capture.y == label)
            if len(subset) > cap:
                subset = np.sort(rng.choice(subset, cap, replace=False))
            x.append(capture.features.iloc[subset])
            y.append(capture.y[subset])
    return pd.concat(x, ignore_index=True), np.concatenate(y)


def raw_scores(model, features, frame):
    if model is None:
        return frame["shape_rate_5s"].to_numpy(dtype=np.float64)
    return model.predict_proba(frame[list(features)])[:, 1]


def metrics(y, score, threshold):
    confusion = counts(y, score >= threshold)
    return {**confusion, **rates(confusion)}


def evaluate(captures, args, folder, manifest):
    result, diagnostic = [], []
    protocols = (
        ("2018_to_2017", ("2018_hulk", "2018_ddos"), ("2017_hulk", "2017_ddos"), "2017_mon"),
        ("2017_to_2018", ("2017_hulk", "2017_ddos"), ("2018_hulk", "2018_ddos"), "2018_benign"),
    )
    for name, train, test, calibration in protocols:
        x, y = train_frame(captures, train, args.train_cap)
        manifest["directions"][name] = {"train": train, "test": test, "calibration": calibration,
                                        "train_rows": len(y), "models": {}}
        for profile, features in [*PROFILES.items(), ("shape_rate_rule", ())]:
            if features:
                model = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=23,
                                           min_child_samples=40, reg_lambda=3, class_weight="balanced",
                                           n_jobs=args.jobs, random_state=42, deterministic=True,
                                           force_col_wise=True, verbosity=-1)
                model.fit(x[list(features)], y)
            else:
                model = None
            cuts = {}
            for key in VALIDATION:
                valid = captures[key]
                scores = raw_scores(model, features, valid.features)
                thresholds = threshold_for_fpr(valid.y, scores, args.max_fpr)
                cut, allowed = thresholds
                if metrics(valid.y, scores, cut)["fp"] > allowed:
                    raise RuntimeError(f"Validation threshold exceeds its budget: {key}")
                cuts[key] = cut
            policies = {"target_normal_day": cuts[calibration], "both_normal_days": max(cuts.values())}
            path = folder / "models" / f"{name}_{profile}.joblib"
            joblib.dump({"model": model, "model_features": features, "thresholds": policies, "windows_seconds": WINDOWS},
                        path, compress=3)
            manifest["directions"][name]["models"][profile] = {"sha256": sha256(path), "thresholds": policies,
                                                               "calibration_cutoffs": cuts}
            write_json(folder / "manifest.json", manifest)
            for key in test:
                held = captures[key]
                scores = raw_scores(model, features, held.features)
                prefix = {"direction": name, "profile": profile, "test": key}
                for policy, threshold in policies.items():
                    row = metrics(held.y, scores, threshold)
                    result.append({**prefix, "threshold_policy": policy, "threshold": threshold, **row})
                # В расчёте используются метки этого же захвата.
                # Результат даёт верхнюю оценку для этого правила при заданном лимите на тесте.
                cut, _ = threshold_for_fpr(held.y, scores, args.max_fpr)
                diagnostic.append({**prefix, **metrics(held.y, scores, cut),
                                   "average_precision": float(average_precision_score(held.y, scores))})
            pd.DataFrame(result).to_csv(folder / "results.csv", index=False)
            pd.DataFrame(diagnostic).to_csv(folder / "threshold_diagnostic.csv", index=False)
            print(name, profile,
                  [(row["test"], round(100 * row["recall"], 3), round(100 * row["false_positive_rate"], 4))
                   for row in result[-4:] if row["threshold_policy"] == "target_normal_day"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input17", type=Path, required=True)
    parser.add_argument("--input18", type=Path, default=Path("data_cse2018"))
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cic_traffic_history"))
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--train-cap", type=int, default=200_000)
    parser.add_argument("--max-fpr", type=float, default=0.001)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize, args.train_cap) < 1 or not 0 <= args.max_fpr < 1:
        parser.error("Require 0 <= max-fpr < 1 and positive chunk, train cap and job counts")
    folder = args.output_dir
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {folder}")
    (folder / "models").mkdir(parents=True, exist_ok=True)
    schema = read_json(args.schema)["features"]
    manifest = {"status": "running", "inputs": {}, "directions": {}, "window_seconds": WINDOWS,
                "max_fpr": args.max_fpr, "train_cap_per_label_per_capture": args.train_cap,
                "script_sha256": sha256(__file__), "known_data": "Previously analyzed captures; historical comparisons",
                "relative_features": RELATIVE, "history_features": HISTORY}
    try:
        captures = {}
        with threadpool_limits(limits=args.jobs):
            for name, year, file, target in CAPTURES:
                start = perf_counter()
                path = (args.input17 if year == 2017 else args.input18) / file
                captures[name] = capture_frame(path, year, target, schema, args.chunksize)
                manifest["inputs"][name] = captures[name].hashes
                print(name, captures[name].hashes, round(perf_counter() - start, 1), "seconds", flush=True)
            evaluate(captures, args, folder, manifest)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(folder / "manifest.json", manifest)


if __name__ == "__main__":
    main()
