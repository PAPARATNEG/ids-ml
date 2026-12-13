"""Классифицировать каждый день CICIDS2017 моделью, обученной на остальных днях."""

from __future__ import annotations

import argparse
import os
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
from preprocess_cicids2017_improved import DAYS, label_to_binary, required_headers
from train_models import RSSMonitor, make_model, probabilities, sha256, write_json

VALIDATION_DAYS = {"monday": "thursday", "tuesday": "wednesday", "wednesday": "thursday",
                   "thursday": "friday", "friday": "thursday"}


@dataclass
class Day:
    x: np.ndarray
    y: np.ndarray
    labels: np.ndarray
    flow_hash: np.ndarray
    feature_hash: np.ndarray
    positions: np.ndarray | None = None


def model_matrix(frame, features):
    numeric = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    finite = (np.isfinite(numeric) & (np.abs(numeric) <= np.finfo(np.float32).max)).all(axis=1)
    x = np.ascontiguousarray(numeric[finite], dtype=np.float32)
    x[x == 0] = 0
    return x, finite


def load_day(path, features, chunksize):
    values, labels, targets, flow_hash, feature_hash, positions = [], [], [], [], [], []
    raw_rows = excluded_labels = invalid_features = 0
    for frame in pd.read_csv(path, usecols=[*features, "Flow ID", "Label"],
                             dtype={"Flow ID": "string", "Label": "string"}, chunksize=chunksize):
        raw_rows += len(frame)
        original, _, excluded, y = label_to_binary(frame["Label"], "exclude")
        excluded_labels += int(excluded.sum())
        frame = frame.loc[~excluded]
        x, finite = model_matrix(frame, features)
        invalid_features += int((~finite).sum())
        flow = frame.loc[finite, "Flow ID"].fillna("").str.strip()
        flow_codes = pd.util.hash_pandas_object(flow, index=False).to_numpy(dtype=np.uint64, copy=True)
        flow_codes[flow.eq("").to_numpy(dtype=bool)] = 0
        feature_codes = pd.util.hash_pandas_object(pd.DataFrame(x, columns=features), index=False).to_numpy(
            dtype=np.uint64)
        values.append(x)
        labels.extend(original.loc[~excluded].iloc[finite].tolist())
        targets.append(y[~excluded][finite])
        flow_hash.append(flow_codes)
        feature_hash.append(feature_codes)
        positions.append(frame.index[finite].to_numpy(dtype=np.int64))
    if not values:
        raise ValueError(f"No usable rows in {path}")
    day = Day(np.concatenate(values), np.concatenate(targets), np.asarray(labels, dtype=str),
              np.concatenate(flow_hash), np.concatenate(feature_hash), np.concatenate(positions))
    if not len(day.y):
        raise ValueError(f"No usable rows in {path}")
    counts = {"raw_rows": raw_rows, "excluded_labels": excluded_labels, "invalid_features": invalid_features,
              "eligible_rows": len(day.y), "normal": int((day.y == 0).sum()), "attack": int((day.y == 1).sum()),
              "sha256": sha256(path)}
    return day, counts


def reserve(*days):
    flow = np.unique(np.concatenate([day.flow_hash[day.flow_hash != 0] for day in days]))
    feature = np.unique(np.concatenate([day.feature_hash for day in days]))
    return flow, feature


def no_overlap(day, reserved):
    flow, feature = reserved
    repeat = np.isin(day.flow_hash, flow)
    identical = np.isin(day.feature_hash, feature)
    removed = repeat | identical
    return ~removed, {"same_flow_id_rows": int(repeat.sum()), "same_feature_rows": int(identical.sum()),
                      "both_matches_rows": int((repeat & identical).sum()), "removed_rows": int(removed.sum())}


def deduplicate_train(days, names, masks):
    codes = np.concatenate([days[name].feature_hash[masks[name]] for name in names])
    targets = np.concatenate([days[name].y[masks[name]] for name in names])
    positions = []
    for label in (0, 1):
        group = np.flatnonzero(targets == label)
        fresh = np.unique(codes[group], return_index=True)[1]
        positions.append(group[fresh])
    keep = np.sort(np.concatenate(positions))
    selected = {}
    offset = 0
    for name in names:
        candidates = np.flatnonzero(masks[name])
        lo, hi = np.searchsorted(keep, (offset, offset + len(candidates)))
        selected[name] = candidates[keep[lo:hi] - offset]
        offset += len(candidates)
    return selected, len(codes) - len(keep)


def counts(y, prediction):
    attack = y == 1
    tp = int((attack & prediction).sum())
    fp = int((~attack & prediction).sum())
    return {"tp": tp, "fp": fp, "fn": int(attack.sum()) - tp, "tn": int((~attack).sum()) - fp}


def rates(confusion):
    tp, fp, fn, tn = (confusion[key] for key in ("tp", "fp", "fn", "tn"))
    return {"normal": tn + fp, "attack": tp + fn,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (tn + fp) if tn + fp else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None}


def by_attack(test, day_name, decision, predicted, seen_labels):
    attack = test.y == 1
    if not attack.any():
        return []
    measured = pd.DataFrame({"category": test.labels[attack], "detected": predicted[attack]})
    groups = measured.groupby("category", sort=True)["detected"].agg(total="size", detected="sum")
    return [{"test_day": day_name, "decision": decision, "category": label,
             "total": int(row["total"]), "detected": int(row["detected"]),
             "missed": int(row["total"] - row["detected"]), "recall": row["detected"] / row["total"],
             "label_seen_in_train": label in seen_labels} for label, row in groups.iterrows()]


def experiment(args, days, features, output, manifest):
    predictions, categories = [], []
    for test_name, validation_name in VALIDATION_DAYS.items():
        test = days[test_name]
        validation = days[validation_name]
        train_names = [name for name in DAYS if name not in (test_name, validation_name)]
        validation_keep, val_removed = no_overlap(validation, reserve(test))
        protected = reserve(test, validation)
        masks, removed = {}, {}
        for name in train_names:
            masks[name], removed[name] = no_overlap(days[name], protected)
        selected, train_duplicates = deduplicate_train(days, train_names, masks)
        train_x = np.concatenate([days[name].x[selected[name]] for name in train_names])
        train_y = np.concatenate([days[name].y[selected[name]] for name in train_names])
        valid_x, valid_y = validation.x[validation_keep], validation.y[validation_keep]
        if len(np.unique(train_y)) != 2 or len(np.unique(valid_y)) != 2:
            raise ValueError(f"Training and validation require both classes for {test_name}")
        seen_labels = {label for name in train_names
                       for label in days[name].labels[selected[name]][days[name].y[selected[name]] == 1]}
        print(f"Test {test_name}: {len(train_y):,} train; {len(valid_y):,} validation; {len(test.y):,} test", flush=True)
        model = make_model("lightgbm", {"lgbm_trees": args.trees, "seed": 42, "jobs": args.jobs})
        with RSSMonitor() as fit_memory:
            start = perf_counter()
            model.fit(train_x, train_y, classifier__eval_X=valid_x, classifier__eval_y=valid_y,
                      classifier__callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
            fit_seconds = perf_counter() - start
        valid_score = probabilities(model, valid_x)
        cutoff, allowed = threshold_for_fpr(valid_y, valid_score, args.max_fpr)
        validation_counts = counts(valid_y, valid_score >= cutoff)
        if validation_counts["fp"] > allowed:
            raise RuntimeError("Validation cutoff exceeds the false-alert budget")
        model_path = output / "models" / f"{test_name}.joblib"
        joblib.dump({"pipeline": model, "feature_columns": features, "threshold": cutoff,
                     "fixed_threshold": 0.5, "test_day": test_name, "train_days": train_names,
                     "validation_day": validation_name}, model_path, compress=3)
        manifest["folds"][test_name] = {"train_days": train_names, "validation_day": validation_name,
            "train_rows": len(train_y), "train_attacks": int((train_y == 1).sum()),
            "validation_rows": len(valid_y), "test_rows": len(test.y), "threshold": cutoff,
            "threshold_fp_allowed_on_validation": allowed, "selected_validation_metrics": {
                **validation_counts, **rates(validation_counts)}, "validation_overlap": val_removed,
            "training_overlap_by_day": removed, "duplicates_removed_from_training": train_duplicates,
            "training_attack_labels": sorted(seen_labels), "fit_seconds": fit_seconds,
            "model_sha256": sha256(model_path), "best_iteration": int(model.named_steps["classifier"].best_iteration_),
            **fit_memory.results("fit")}
        # Фиксируем выбор до расчёта прогнозов на отложенном дне.
        write_json(output / "manifest.json", manifest)
        del train_x, train_y, valid_x, valid_y
        score = probabilities(model, test.x)
        ap = float(average_precision_score(test.y, score)) if (test.y == 1).any() else None
        for decision, threshold in (("fixed_0_5", 0.5), ("validation_fpr", cutoff)):
            predicted = score >= threshold
            confusion = counts(test.y, predicted)
            predictions.append({"day": test_name, "decision": decision, "threshold": threshold,
                                **confusion, **rates(confusion), "average_precision": ap})
            groups = by_attack(test, test_name, decision, predicted, seen_labels)
            if sum(row["detected"] for row in groups) != confusion["tp"] or sum(
                    row["missed"] for row in groups) != confusion["fn"]:
                raise RuntimeError("Attack category counts disagree with the daily confusion matrix")
            categories.extend(groups)
        pd.DataFrame(predictions).to_csv(output / "metrics_by_day.csv", index=False)
        print(f"Finished {test_name}: fixed recall={predictions[-2]['recall']}; "
              f"validation cutoff recall={predictions[-1]['recall']}", flush=True)
    pd.DataFrame(categories).to_csv(output / "metrics_by_attack_type.csv", index=False)
    aggregate = pd.DataFrame(categories).groupby(["decision", "category"], as_index=False).agg(
        total=("total", "sum"), detected=("detected", "sum"), missed=("missed", "sum"))
    aggregate["recall"] = aggregate["detected"] / aggregate["total"]
    aggregate.to_csv(output / "attack_type_totals.csv", index=False)
    grouped = pd.DataFrame(predictions).groupby("decision", sort=False)
    totals = []
    for decision, rows in grouped:
        confusion = {key: int(rows[key].sum()) for key in ("tp", "fp", "fn", "tn")}
        totals.append({"decision": decision, **confusion, **rates(confusion)})
    pd.DataFrame(totals).to_csv(output / "overall.csv", index=False)
    print(pd.DataFrame(totals).to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cicids_all_days"))
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=40_000)
    parser.add_argument("--trees", type=int, default=600)
    parser.add_argument("--max-fpr", type=float, default=0.001)
    args = parser.parse_args(argv)
    if not 0 <= args.max_fpr < 1 or min(args.jobs, args.chunksize, args.trees) < 1:
        parser.error("Require 0 <= max-fpr < 1 and positive jobs, chunksize, trees")
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    paths = [args.input_dir / f"{day}.csv" for day in DAYS]
    _, features = required_headers(paths)
    if len(features) != 82:
        raise ValueError(f"Expected 82 features, got {len(features)}")
    (output / "models").mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "target_fpr_on_validation": args.max_fpr, "fixed_threshold": 0.5,
                "features": features, "days": {}, "folds": {}, "script_sha256": sha256(__file__),
                "overlap_unit": "64-bit hash of Flow ID or ordered float32 model features; prioritize test rows",
                "test_policy": "Keep every eligible row, including repeated flows; remove Attempted and invalid rows",
                "dataset_context": "Previously analyzed benchmark; this is a leave-day-out replay across five models",
                "jobs": args.jobs, "trees": args.trees, "seed": 42}
    try:
        with threadpool_limits(limits=args.jobs):
            days = {}
            for name, path in zip(DAYS, paths):
                days[name], manifest["days"][name] = load_day(path, features, args.chunksize)
                print(f"{name}: {len(days[name].y):,} eligible flows", flush=True)
            experiment(args, days, features, output, manifest)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
