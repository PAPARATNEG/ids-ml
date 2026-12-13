"""Сравнить переносимые классификаторы по признакам потоков на полных отдельных выгрузках."""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cic_cross_dataset import CORE_2017, FEATURES as CORE_FEATURES, core_features, header_mapping, rate_check
from cicids_all_days import model_matrix
from cicids_context import PORT_GROUPS, RATE_FIELDS
from cicids_coverage import DAILY_LIMIT
from cicids_transfer_coverage import LABELS
from compare_ids_budgets import cutoff_for_normals
from preprocess_cicids2017_improved import DAYS, label_to_binary, required_headers
from replay_ids import metrics
from train_models import probabilities, sha256, write_json
from validate_cicids_external import input_header

MODES = ("core_and_service", "shared_columns_and_service")
REFERENCE_BUDGET = 0.0005


def get_shared_columns(input17, calibration, tii):
    paths = [input17 / f"{name}.csv" for name in DAYS]
    _, features = required_headers(paths)
    mapping, _ = header_mapping(features, calibration)
    tii_header = set(input_header(tii))
    shared = [name for name in features if mapping[name] and name in tii_header]
    if not set((*CORE_2017, *RATE_FIELDS)) <= set(shared):
        raise ValueError("Core flow or rate columns differ across the sources")
    return paths, features, shared


def chunks(path, source, fields, batch, stats):
    if source == "2018":
        mapping, label_field = header_mapping(fields, path)
    else:
        mapping, label_field = dict(zip(fields, fields)), "Label"
    numeric = [mapping[name] for name in fields]
    if None in numeric or len(set(numeric)) != len(numeric):
        raise ValueError(f"Incomplete or ambiguous shared columns: {path}")
    label_fields = [label_field, "Traffic Subtype"] if source == "tii" else [label_field]
    protocol = fields.index("Protocol")
    core_columns = [fields.index(name) for name in CORE_2017]
    rate_columns = [fields.index("Flow Packets/s"), fields.index("Flow Bytes/s")]
    for frame in pd.read_csv(path, usecols=[*numeric, *label_fields, "Dst Port"], chunksize=batch,
                             dtype=dict.fromkeys(label_fields, "string"), low_memory=False):
        raw_labels = frame[label_field].str.strip()
        if source == "2017":
            category, _, excluded, y = label_to_binary(raw_labels, "exclude")
            normal = y == 0
        elif source == "2018":
            category = raw_labels.str.lower().map(LABELS)
            normal = category.eq("BENIGN").fillna(False).to_numpy(dtype=bool)
            proto = pd.to_numeric(frame[mapping["Protocol"]], errors="coerce").to_numpy(dtype=np.float64)
            excluded = category.isna().to_numpy() | (category.eq("DDoS").fillna(False).to_numpy(dtype=bool) & (proto != 6))
        else:
            category = frame["Traffic Subtype"].str.strip()
            labels = raw_labels.str.lower()
            normal = labels.eq("benign").fillna(False).to_numpy(dtype=bool)
            excluded = (~labels.isin(("benign", "malicious")) | category.isna()
                        | category.eq("").fillna(True)).to_numpy(dtype=bool)
        x, finite = model_matrix(frame, numeric)
        raw = x[:, core_columns].astype(np.float64)
        valid_core = (raw >= 0).all(axis=1) & (raw <= 1e15).all(axis=1) & (x[:, protocol] <= 255)
        keep = ~excluded[finite] & valid_core
        x = x[keep]
        ordinary = normal[finite][keep]
        labels = category[finite].iloc[keep].to_numpy(dtype=str)
        service = pd.to_numeric(frame["Dst Port"], errors="coerce").iloc[finite].iloc[keep]
        service = service.map(PORT_GROUPS).fillna(0).to_numpy(dtype=np.float32)
        raw = raw[keep]
        rate_check(raw, x[:, rate_columns], stats)
        stats.update({"input_rows": len(frame), "unknown_label_rows": int(excluded.sum()),
                      "known_rows_unscored": int((~excluded & ~finite).sum() + (~excluded[finite] & ~valid_core).sum()),
                      "scored_normal_rows": int(ordinary.sum()), "scored_attack_rows": int((~ordinary).sum())})
        if len(x):
            derived = core_features(raw)
            yield np.column_stack((derived, service)), np.column_stack((x, service)), labels, ordinary


def train_models(args, paths, fields):
    samples, stats = [], {}
    for path in paths:
        stats[path.stem] = {"sha256": sha256(path)}
        info = Counter()
        print(f"Loading training {path.name}", flush=True)
        samples.extend(chunks(path, "2017", fields, args.chunksize, info))
        stats[path.stem].update(info)
    core, full, labels, ordinary = (np.concatenate(part) for part in zip(*samples))
    del samples
    rng = np.random.default_rng(42)
    keep = []
    for name in np.unique(labels):
        rows = np.flatnonzero(labels == name)
        cap = args.normal_cap if name.upper() == "BENIGN" else args.attack_cap
        keep.append(rng.choice(rows, min(cap, len(rows)), replace=False))
    index = np.sort(np.concatenate(keep))
    classes, group, sizes = np.unique(labels[index], return_inverse=True, return_counts=True)
    weight = np.clip(np.sqrt(20_000 / sizes), 1.0, 40.0)
    weight[np.char.upper(classes) == "BENIGN"] = 1.0
    models = {}
    for name, matrix in zip(MODES, (core, full)):
        print(f"Training {name}", flush=True)
        classifier = lgb.LGBMClassifier(n_estimators=args.trees, learning_rate=0.07, num_leaves=63, min_child_samples=5,
            reg_lambda=1, n_jobs=args.jobs, random_state=42, deterministic=True, force_col_wise=True, verbosity=-1)
        classifier.fit(matrix[index], ~ordinary[index], sample_weight=weight[group])
        models[name] = classifier
    return models, stats, dict(zip(classes.tolist(), sizes.tolist()))


def calibrate(models, path, fields, args):
    stats = Counter()
    scores = defaultdict(list)
    for core, full, _, normal in chunks(path, "2018", fields, args.chunksize, stats):
        if normal.any():
            for name, matrix in zip(MODES, (core, full)):
                scores[name].append(probabilities(models[name], matrix[normal]))
    cuts, audit = {}, {}
    for name in MODES:
        values = np.concatenate(scores[name])
        cuts[name] = cutoff_for_normals(values, REFERENCE_BUDGET)
        audit[name] = {"normal": len(values), "fp": int((values >= cuts[name]).sum())}
    return cuts, dict(stats), audit


def evaluate_source(models, cuts, path, source, fields, args):
    stats = Counter()
    group_counts = defaultdict(Counter)
    for core, full, labels, normal in chunks(path, source, fields, args.chunksize, stats):
        for name, matrix in zip(MODES, (core, full)):
            alerted = probabilities(models[name], matrix) >= cuts[name]
            grouped = pd.DataFrame({"category": labels, "ordinary": normal, "alerted": alerted}).groupby(
                ["category", "ordinary"], observed=True)["alerted"].agg(total="size", alerts="sum")
            for (category, ordinary), row in grouped.iterrows():
                group_counts[name, category, bool(ordinary)].update(total=int(row["total"]), alerts=int(row["alerts"]))
    details, overall = [], []
    for (name, category, ordinary), row in sorted(group_counts.items()):
        details.append({"dataset": source, "model": name, "category": category,
                        "kind": "benign" if ordinary else "attack", "rows": row["total"], "alerts": row["alerts"],
                        "alert_rate": row["alerts"] / row["total"]})
    for name in MODES:
        group = [row for row in details if row["model"] == name]
        attack = [row for row in group if row["kind"] == "attack"]
        normal = [row for row in group if row["kind"] == "benign"]
        totals = metrics({"tp": sum(row["alerts"] for row in attack), "fp": sum(row["alerts"] for row in normal),
                          "fn": sum(row["rows"] - row["alerts"] for row in attack),
                          "tn": sum(row["rows"] - row["alerts"] for row in normal)})
        overall.append({"dataset": source, "model": name, **totals, "unknown_label_rows": stats["unknown_label_rows"],
                        "known_rows_unscored": stats["known_rows_unscored"], "within_limit": bool(totals["normal"] and
                            totals["fp"] <= math.floor(totals["normal"] * DAILY_LIMIT))})
    return overall, details, dict(stats)


def run(args, manifest):
    paths, full_features, fields = get_shared_columns(args.input17, args.calibration18, args.test_tii)
    tests = [("tii", args.test_tii)]
    if args.test18:
        tests.append(("2018", args.test18))
    checksums = [sha256(path) for path in [*paths, args.calibration18, *(path for _, path in tests)]]
    if len(set(checksums)) != len(checksums):
        raise ValueError("Every training, calibration and test capture must be distinct")
    manifest.update(shared_columns=fields, omitted_columns=[name for name in full_features if name not in fields])
    models, manifest["training"], manifest["sampled_by_label"] = train_models(args, paths, fields)
    cuts, cal_rows, cal_metrics = calibrate(models, args.calibration18, fields, args)
    manifest["calibration"] = {"input": str(args.calibration18.resolve()), "sha256": checksums[len(paths)],
                               "rows": cal_rows, "models": cal_metrics}
    manifest["thresholds"], manifest["models"] = cuts, {}
    for name, model in models.items():
        destination = args.output_dir / f"{name}.joblib"
        columns = CORE_FEATURES if name == "core_and_service" else fields
        joblib.dump({"pipeline": model, "columns": [*columns, "service_group"], "threshold": cuts[name]},
                    destination, compress=3)
        manifest["models"][name] = sha256(destination)
    write_json(args.output_dir / "manifest.json", manifest)
    overall, details = [], []
    for (source, path), digest in zip(tests, checksums[len(paths) + 1:]):
        print(f"Evaluating {path.name} with frozen cutoffs", flush=True)
        counts, groups, stats = evaluate_source(models, cuts, path, source, fields, args)
        if sha256(path) != digest:
            raise RuntimeError(f"Test capture changed: {path}")
        manifest["test"][source] = {"input": str(path.resolve()), "sha256": digest, **stats}
        overall.extend(counts)
        details.extend(groups)
    pd.DataFrame(overall).to_csv(args.output_dir / "summary.csv", index=False)
    pd.DataFrame(details).to_csv(args.output_dir / "metrics_by_category.csv", index=False)
    print(pd.DataFrame(overall)[["dataset", "model", "recall", "false_positive_rate", "within_limit"]]
          .to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input17", type=Path, required=True)
    parser.add_argument("--calibration18", type=Path, required=True)
    parser.add_argument("--test-tii", type=Path, required=True)
    parser.add_argument("--test18", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trees", type=int, default=180)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--normal-cap", type=int, default=350_000)
    parser.add_argument("--attack-cap", type=int, default=55_000)
    args = parser.parse_args(argv)
    if min(args.trees, args.jobs, args.chunksize, args.normal_cap, args.attack_cap) < 1:
        parser.error("Require positive resource parameters")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "test": {}, "script_sha256": sha256(__file__), "false_positive_limit": DAILY_LIMIT,
                "reference_budget": REFERENCE_BUDGET,
                "scope": "Flow-only transfer. Matching column names do not establish equivalent exporter semantics. TII contains separately exported traffic types."}
    path = args.output_dir / "manifest.json"
    try:
        with threadpool_limits(limits=args.jobs):
            run(args, manifest)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(path, manifest)


if __name__ == "__main__":
    main()
