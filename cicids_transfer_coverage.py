"""Проверить модель с общими признаками CICIDS на отдельных захватах CSE-CIC-IDS2018."""

from __future__ import annotations

import argparse
import io
import math
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cic_cross_dataset import CORE_2017, FEATURES, core_features, header_mapping
from cicids_all_days import counts
from cicids_context import PORT_GROUPS, RATE_FIELDS
from compare_ids_budgets import cutoff_for_normals
from preprocess_cicids2017_improved import DAYS, label_to_binary
from replay_ids import metrics
from train_models import probabilities, sha256, write_json

LABELS = {"benign": "BENIGN", "ftp-bruteforce": "FTP-Patator", "ssh-bruteforce": "SSH-Patator",
          "dos attacks-goldeneye": "DoS GoldenEye", "dos attacks-hulk": "DoS Hulk",
          "dos attacks-slowloris": "DoS Slowloris", "dos attacks-slowhttptest": "DoS Slowhttptest",
          "ddos attacks-loic-http": "DDoS", "bot": "Botnet", "infilteration": "Infiltration",
          "infiltration": "Infiltration", "brute force -web": "Web Attack - Brute Force",
          "brute force -xss": "Web Attack - XSS", "sql injection": "Web Attack - SQL Injection"}
PUBLIC_AWS = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20Algorithms"
EXTERNAL = {
    "2018-02-14": ("cse2018_login_2018-02-14.csv", "Wednesday-14-02-2018", "login"),
    "2018-02-15": ("cse2018_benign_2018-02-15.csv", "Thursday-15-02-2018", None),
    "2018-02-16": ("cse2018_hulk_2018-02-16.csv", "Friday-16-02-2018", None),
    "2018-02-20": ("cse2018_ddos_2018-02-20.csv", "Thuesday-20-02-2018", None),
    "2018-02-22": ("cse2018_web_2018-02-22.csv", "Thursday-22-02-2018", None),
    "2018-02-28": ("cse2018_infiltration_2018-02-28.csv", "Wednesday-28-02-2018", "infiltration"),
    "2018-03-02": ("cse2018_bot_2018-03-02.csv", "Friday-02-03-2018", None),
}
CALIBRATION = "cse2018_ddos_2018-02-21.csv"
BUDGET = 0.001


def complete_prefix(path):
    raw = path.read_bytes()
    last = raw.rfind(b"\n")
    if last < 0:
        raise ValueError(f"No complete CSV line: {path}")
    return raw[:last + 1]


def external_parts(folder, name, slice_prefix):
    full = folder / name
    if full.is_file():
        yield full, full, {"coverage": "full", "sha256": sha256(full)}
        return
    partial = folder / (name + ".partial")
    if not partial.is_file():
        return
    prefix = complete_prefix(partial)
    header = prefix.splitlines(keepends=True)[0]
    yield partial, io.BytesIO(prefix), {"coverage": "prefix", "used_bytes": len(prefix), "sha256": sha256(partial)}
    if slice_prefix:
        for path in sorted((folder / "slices").glob(f"{slice_prefix}-*.csvpart")):
            raw = complete_prefix(path)
            first = raw.index(b"\n") + 1
            data = header + raw[first:]
            yield partial, io.BytesIO(data), {"coverage": "range", "file": str(path.resolve()),
                "start_offset": int(path.stem.rsplit("-", 1)[1]), "used_bytes": len(raw) - first, "sha256": sha256(path)}


def chunks(path, stream, year, chunksize):
    if year == 2017:
        mapping, label_name = dict(zip((*CORE_2017, *RATE_FIELDS), (*CORE_2017, *RATE_FIELDS))), "Label"
    else:
        mapping, label_name = header_mapping((*CORE_2017, *RATE_FIELDS), path)
    core = [mapping[name] for name in CORE_2017]
    rates = [mapping[name] for name in RATE_FIELDS]
    for frame in pd.read_csv(stream, usecols=[*core, *rates, "Dst Port", label_name], chunksize=chunksize,
                             dtype={label_name: "string"}, low_memory=False):
        x = frame[core].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        rate = frame[rates].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        port = pd.to_numeric(frame["Dst Port"], errors="coerce")
        valid = (np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1) & (x <= 1e15).all(axis=1)
                 & (x[:, 0] <= 255) & np.isfinite(rate).all(axis=1))
        if year == 2017:
            label, _, excluded, _ = label_to_binary(frame[label_name], "exclude")
        else:
            label = frame[label_name].str.strip().str.lower().map(LABELS)
            excluded = label.isna().to_numpy() | (label.eq("DDoS").to_numpy() & (x[:, 0] != 6))
        mask = valid & ~excluded
        service = port[mask].map(PORT_GROUPS).fillna(0).to_numpy(dtype=np.float32)
        yield np.column_stack((core_features(x[mask]), service)), label[mask].to_numpy(dtype=str)


def adaptation_training_rows(matrix):
    signatures = pd.util.hash_pandas_object(pd.DataFrame(matrix), index=False).to_numpy(dtype=np.uint64)
    return signatures % 5 < 3


def train(args):
    matrices, labels, inputs = [], [], {}
    for day in DAYS:
        path = args.input17 / f"{day}.csv"
        inputs[day] = {"path": str(path.resolve()), "sha256": sha256(path)}
        for x, y in chunks(path, path, 2017, args.chunksize):
            matrices.append(x)
            labels.append(y)
    x, y = np.concatenate(matrices), np.concatenate(labels)
    rng = np.random.default_rng(42)
    sampled = []
    for name in np.unique(y):
        positions = np.flatnonzero(y == name)
        cap = args.normal_cap if name == "BENIGN" else args.attack_cap
        sampled.append(rng.choice(positions, min(cap, len(positions)), replace=False))
    sample = np.sort(np.concatenate(sampled))
    sample_x, sample_labels = x[sample], y[sample]
    adapted_rows = 0
    if args.adapt_benign:
        path = args.input18 / CALIBRATION
        calibration_parts = [x[(y == "BENIGN") & adaptation_training_rows(x)]
                             for x, y in chunks(path, path, 2018, args.chunksize)]
        target_normals = np.concatenate(calibration_parts)
        adapted_rows = len(target_normals)
        if not adapted_rows:
            raise RuntimeError("The adaptation source contains no training normals")
        sample_x = np.concatenate((sample_x, target_normals))
        sample_labels = np.concatenate((sample_labels, np.full(adapted_rows, "BENIGN")))
    categories, codes, n = np.unique(sample_labels, return_counts=True, return_inverse=True)
    weight = np.clip(np.sqrt(20_000 / n), 1.0, 40.0)
    weight[categories == "BENIGN"] = 1.0
    model = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.07, num_leaves=63, min_child_samples=5,
        reg_lambda=1.0, deterministic=True, force_col_wise=True, verbosity=-1, n_jobs=args.jobs, random_state=42)
    model.fit(sample_x, sample_labels != "BENIGN", sample_weight=weight[codes])
    return model, inputs, dict(zip(categories.tolist(), n.tolist())), adapted_rows


def score_source(model, parts, chunksize, *, normal_only=False, holdout_normals=False):
    labels, scores, records = [], [], []
    for path, stream, info in parts:
        count = 0
        for x, y in chunks(path, stream, 2018, chunksize):
            if normal_only:
                keep = y == "BENIGN"
                if holdout_normals:
                    keep &= ~adaptation_training_rows(x)
                x, y = x[keep], y[keep]
            if not len(y):
                continue
            labels.append(y)
            scores.append(probabilities(model, x))
            count += len(y)
        records.append({"path": str(path.resolve()), **info, "scored_rows": count})
    if not labels:
        return np.empty(0, dtype=str), np.empty(0, dtype=np.float64), records
    return np.concatenate(labels), np.concatenate(scores), records


def run(args, manifest):
    print("Training shared flow features on CICIDS2017", flush=True)
    model, inputs, samples, adapted_rows = train(args)
    manifest.update(training=inputs, training_by_label=samples, adapted_benign_rows=adapted_rows)
    cal_path = args.input18 / CALIBRATION
    cal_parts = [(cal_path, cal_path, {"coverage": "full", "sha256": sha256(cal_path)})]
    _, normal_scores, manifest["calibration"] = score_source(model, cal_parts, args.chunksize, normal_only=True,
                                                               holdout_normals=args.adapt_benign)
    threshold = cutoff_for_normals(normal_scores, BUDGET / 2)
    bundle = args.output_dir / "core_transfer.joblib"
    joblib.dump({"pipeline": model, "feature_columns": [*FEATURES, "service_group"], "threshold": threshold}, bundle,
                compress=3)
    manifest.update(threshold=threshold, model_sha256=sha256(bundle), calibration_normal=len(normal_scores),
                    calibration_fp=int((normal_scores >= threshold).sum()))
    write_json(args.output_dir / "manifest.json", manifest)
    daily, by_attack = [], []
    for day, (filename, key, prefix) in EXTERNAL.items():
        print(f"Checking separate {day} capture", flush=True)
        parts = external_parts(args.input18, filename, prefix)
        y, scores, records = score_source(model, parts, args.chunksize)
        if not len(y):
            continue
        manifest["external"][day] = {"url": f"{PUBLIC_AWS}/{key}_TrafficForML_CICFlowMeter.csv", "parts": records}
        normal = y == "BENIGN"
        coverage = "full" if records[0]["coverage"] == "full" else "partial"
        if normal.any():
            upper_bound = cutoff_for_normals(scores[normal], BUDGET)
        else:
            upper_bound = None
        for name, cut in (("external_calibration", threshold), ("test_normals_diagnostic", upper_bound)):
            if cut is None:
                continue
            pred = scores >= cut
            row = metrics(counts(~normal, pred))
            daily.append({"day": day, "coverage": coverage, "decision": name, "threshold": cut, **row,
                          "within_limit": bool(row["normal"] and row["fp"] <= math.floor(row["normal"] * BUDGET))})
            for category in np.unique(y[~normal]):
                attack = y == category
                total, hit = int(attack.sum()), int((pred & attack).sum())
                by_attack.append({"day": day, "coverage": coverage, "decision": name, "category": category,
                                  "attack": total, "detected": hit, "recall": hit / total})
        write_json(args.output_dir / "manifest.json", manifest)
    pd.DataFrame(daily).to_csv(args.output_dir / "metrics_by_capture.csv", index=False)
    pd.DataFrame(by_attack).to_csv(args.output_dir / "metrics_by_attack_type.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input17", type=Path, required=True)
    parser.add_argument("--input18", type=Path, default=Path("data_cse2018"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--normal-cap", type=int, default=350_000)
    parser.add_argument("--attack-cap", type=int, default=55_000)
    parser.add_argument("--adapt-benign", action="store_true", help="Train with separate benign feature groups from 2018-02-21")
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize, args.normal_cap, args.attack_cap) < 1:
        parser.error("Require positive resource parameters")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "scope": "Independent recordings. Common flow features and service groups only.",
                "adapt_benign": args.adapt_benign,
                "daily_fpr_limit": BUDGET, "calibration_fpr_limit": BUDGET / 2, "external": {},
                "script_sha256": sha256(__file__)}
    destination = args.output_dir / "manifest.json"
    write_json(destination, manifest)
    try:
        with threadpool_limits(limits=args.jobs):
            run(args, manifest)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(destination, manifest)


if __name__ == "__main__":
    main()
