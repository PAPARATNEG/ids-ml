"""Измерить покрытие атак на раздельных интервалах CICIDS2017 с пассивными правилами сканирования."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cicids_all_days import Day, counts, deduplicate_train, load_day, no_overlap, reserve
from cicids_context import (FEATURES as CONTEXT_FEATURES, SCAN_PAIR_MIN_PORTS, SCAN_PAIR_WINDOW,
                            SCAN_SOURCE_MIN_PORTS, SCAN_SOURCE_WINDOW, TIME_NA, WEB_MIN_COUNT,
                            read_context, scan_alerts)
from compare_ids_budgets import cutoff_for_normals
from preprocess_cicids2017_improved import DAYS, required_headers
from replay_ids import metrics
from train_models import probabilities, sha256, write_json

FOLDS = 5
BLOCK_US = 60 * 1_000_000
DAILY_LIMIT = 0.001
ATTACK_TARGET = 0.8
ML_BUDGETS = (0.0, 0.00005, 0.0001, 0.00015, 0.00035)
SESSION_GAP_US = 120 * 1_000_000


def block_folds(completed_us, feature_hash):
    assignment = (completed_us // BLOCK_US % FOLDS).astype(np.int8)
    unknown = completed_us == TIME_NA
    assignment[unknown] = (feature_hash[unknown] % FOLDS).astype(np.int8)
    return assignment


def session_signatures(flow_hash, completed_us, duration_us, day_number):
    """Оставить интервалы одного соединения вместе, в том числе на границах минут."""
    starts = completed_us.copy()
    with_time = completed_us != TIME_NA
    starts[with_time] -= np.rint(np.clip(duration_us[with_time], 0, 1e15)).astype(np.int64)
    order = np.lexsort((starts, flow_hash))
    ids, ends, first = flow_hash[order], completed_us[order], starts[order]
    prior_end = pd.Series(ends).groupby(ids, sort=False).cummax().to_numpy()
    new = np.ones(len(ids), dtype=bool)
    new[1:] = ((ids[1:] != ids[:-1]) | (ids[1:] == 0)
               | ((prior_end[:-1] != TIME_NA) & (first[1:] != TIME_NA)
                  & (first[1:] > prior_end[:-1] + SESSION_GAP_US)))
    result = np.empty(len(ids), dtype=np.uint64)
    result[order] = (np.uint64(day_number + 1) << np.uint64(32)) + np.cumsum(new, dtype=np.uint64)
    return result


def contextual_day(sample, context, features, day_number):
    position = sample.positions
    completed = context.completed_us[position]
    durations = sample.x[:, features.index("Flow Duration")]
    sessions = session_signatures(sample.flow_hash, completed, durations, day_number)
    x = np.column_stack((sample.x, context.x[position]))
    signature = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy(dtype=np.uint64)
    return Day(x, sample.y, sample.labels, sessions, signature, position)


def subset(day, mask):
    # Для проверки пересечений достаточно сигнатур строк, отложенных для оценки.
    return Day(None, day.y[mask], None, day.flow_hash[mask], day.feature_hash[mask])


def development_masks(days, assignment, fold):
    test = {name: assignment[name] == fold for name in DAYS}
    calibration = {name: assignment[name] == (fold + 1) % FOLDS for name in DAYS}
    test_reserve = reserve(*(subset(days[name], test[name]) for name in DAYS))
    protected = reserve(*(subset(days[name], test[name] | calibration[name]) for name in DAYS))
    train_masks, valid_masks, audit = {}, {}, {}
    for name in DAYS:
        train_keep, _ = no_overlap(days[name], protected)
        valid_keep, _ = no_overlap(days[name], test_reserve)
        train_masks[name] = train_keep & ~(test[name] | calibration[name])
        valid_masks[name] = valid_keep & calibration[name]
        audit[name] = {"test": int(test[name].sum()), "training_candidates": int(train_masks[name].sum()),
                       "calibration_candidates": int(valid_masks[name].sum()),
                       "calibration_overlap_removed": int((calibration[name] & ~valid_keep).sum())}
    return train_masks, valid_masks, test, audit


def sample_train_indices(days, candidates, cap_normal, cap_type, seed):
    rng = np.random.default_rng(seed)
    normal = {}
    attack_days, attack_rows, attack_labels = [], [], []
    for i, name in enumerate(DAYS):
        selected = candidates[name]
        y = days[name].y[selected]
        benign = selected[y == 0]
        normal[name] = rng.choice(benign, min(len(benign), cap_normal), replace=False)
        attack = selected[y == 1]
        attack_days.append(np.full(len(attack), i, dtype=np.int8))
        attack_rows.append(attack)
        attack_labels.append(days[name].labels[attack])
    origins, positions, labels = map(np.concatenate, (attack_days, attack_rows, attack_labels))
    chosen = []
    for label in np.unique(labels):
        pool = np.flatnonzero(labels == label)
        chosen.append(rng.choice(pool, min(len(pool), cap_type), replace=False))
    keep = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
    return {name: np.sort(np.r_[normal[name], positions[keep][origins[keep] == i]]) for i, name in enumerate(DAYS)}


def train_model(days, masks, args, fold):
    candidates, duplicate_count = deduplicate_train(days, DAYS, masks)
    indices = sample_train_indices(days, candidates, args.normal_cap, args.attack_cap, 42 + fold)
    x = np.concatenate([days[name].x[indices[name]] for name in DAYS])
    y = np.concatenate([days[name].y[indices[name]] for name in DAYS])
    labels = np.concatenate([days[name].labels[indices[name]] for name in DAYS])
    categories, codes, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    weights = np.clip(np.sqrt(20_000 / sizes), 1.0, 40.0)
    weights[categories == "BENIGN"] = 1.0
    if not np.any(y == 0) or not np.any(y == 1):
        raise ValueError(f"Both classes are required for fold {fold}")
    model = lgb.LGBMClassifier(n_estimators=args.trees, learning_rate=0.07, num_leaves=63,
        min_child_samples=5, reg_lambda=1.0, deterministic=True, force_col_wise=True, verbosity=-1,
        n_jobs=args.jobs, random_state=42)
    model.fit(x, y, sample_weight=weights[codes])
    return model, {"training_rows": len(y), "duplicates_removed": duplicate_count,
                  "training_by_label": {name: int(n) for name, n in zip(categories, sizes)}}


def calibration_cutoffs(model, days, valid):
    scored = {}
    for name, sample in days.items():
        mask = valid[name] & (sample.y == 0)
        if not mask.any():
            raise RuntimeError(f"No overlap-free calibration normals for {name}")
        scored[name] = probabilities(model, sample.x[mask])
    return {str(budget): max(cutoff_for_normals(values, budget) for values in scored.values())
            for budget in ML_BUDGETS}


def summarize(output, days, predictions, training_seen):
    daily, by_attack = [], []
    for decision, alert in predictions.items():
        for day in DAYS:
            sample, flags = days[day], alert[day]
            row = metrics(counts(sample.y, flags))
            daily.append({"mode": decision, "day": day, **row, "fp_limit": math.floor(row["normal"] * DAILY_LIMIT),
                          "within_daily_limit": row["fp"] <= math.floor(row["normal"] * DAILY_LIMIT)})
            for category in np.unique(sample.labels[sample.y == 1]):
                group = sample.labels == category
                total = int(group.sum())
                detected = int(flags[group].sum())
                seen = int((training_seen[day] & group).sum()) if decision.startswith("hybrid") else None
                by_attack.append({"mode": decision, "day": day, "category": category, "attack": total,
                                  "detected": detected, "missed": total - detected, "recall": detected / total,
                                  "rows_with_category_in_training": seen, "meets_recall_target": detected / total >= ATTACK_TARGET})
    daily, by_attack = pd.DataFrame(daily), pd.DataFrame(by_attack)
    daily.to_csv(output / "metrics_by_day.csv", index=False)
    by_attack.to_csv(output / "metrics_by_attack_type.csv", index=False)
    overall = []
    for mode, group in daily.groupby("mode", sort=False):
        all_metrics = metrics({key: int(group[key].sum()) for key in ("tp", "fp", "fn", "tn")})
        categories = by_attack[by_attack["mode"] == mode]
        overall.append({"mode": mode, **all_metrics, "worst_daily_fpr": group["false_positive_rate"].max(),
                        "days_within_limit": int(group["within_daily_limit"].sum()),
                        "types_meeting_target": int(categories["meets_recall_target"].sum()),
                        "tested_types": len(categories)})
    result = pd.DataFrame(overall)
    result.to_csv(output / "summary.csv", index=False)
    print(result[["mode", "tp", "fp", "recall", "worst_daily_fpr", "days_within_limit", "types_meeting_target"]]
          .to_string(index=False), flush=True)
    eligible = result[result["days_within_limit"] == len(DAYS)]
    if eligible.empty:
        return None
    return str(eligible.sort_values(["types_meeting_target", "tp", "fp"], ascending=[False, False, True]).iloc[0]["mode"])


def run(args, manifest):
    paths = [args.input_dir / f"{name}.csv" for name in DAYS]
    _, features = required_headers(paths)
    days, assignment, web, scan, tcp_anomaly = {}, {}, {}, {}, {}
    for day_number, (name, path) in enumerate(zip(DAYS, paths)):
        print(f"Reading {name}", flush=True)
        sample, manifest["captures"][name] = load_day(path, features, args.chunksize)
        context = read_context(path)
        if len(context.x) != manifest["captures"][name]["raw_rows"]:
            raise ValueError(f"History and model rows do not align for {name}")
        days[name] = contextual_day(sample, context, features, day_number) if args.profile == "context" else sample
        assignment[name] = block_folds(context.completed_us[sample.positions], sample.feature_hash)
        web[name] = context.web_history[sample.positions] >= WEB_MIN_COUNT
        scan[name] = scan_alerts(context)[sample.positions]
        tcp_anomaly[name] = (context.large_response | context.persistent_upload)[sample.positions]

    model_features = [*features, *CONTEXT_FEATURES] if args.profile == "context" else features
    manifest["features"] = model_features

    web_scan = {name: web[name] | scan[name] for name in DAYS}
    rules = {name: web_scan[name] | tcp_anomaly[name] for name in DAYS}
    flags = {str(budget): {name: rules[name].copy() for name in DAYS} for budget in ML_BUDGETS}
    training_seen = {name: np.zeros(len(day.y), dtype=bool) for name, day in days.items()}
    model_dir = args.output_dir / "models"
    model_dir.mkdir()
    for fold in range(FOLDS):
        train, valid, test, audit = development_masks(days, assignment, fold)
        model, fit = train_model(days, train, args, fold)
        cutoffs = calibration_cutoffs(model, days, valid)
        model_path = model_dir / f"fold_{fold}.joblib"
        joblib.dump({"pipeline": model, "feature_columns": model_features, "flow_columns": features,
                     "threshold": cutoffs[str(ML_BUDGETS[0])],
                     "thresholds": cutoffs, "fold": fold, "training_by_label": fit["training_by_label"]}, model_path, compress=3)
        manifest["folds"][str(fold)] = {**fit, "thresholds": cutoffs, "days": audit, "model_sha256": sha256(model_path)}
        write_json(args.output_dir / "manifest.json", manifest)
        print(f"Fold {fold}: {fit['training_rows']:,} train, {sum(x['test'] for x in audit.values()):,} test", flush=True)
        for name, sample in days.items():
            test_mask = test[name]
            score = probabilities(model, sample.x[test_mask])
            training_seen[name][test_mask] = np.isin(sample.labels[test_mask], list(fit["training_by_label"]))
            for budget, threshold in cutoffs.items():
                flags[budget][name][test_mask] |= score >= threshold
    selected = summarize(args.output_dir, days, {"web_60s": web, "web_and_scan": web_scan, "network_rules": rules,
                         **{f"hybrid_ml_{budget}": decision for budget, decision in flags.items()}}, training_seen)
    manifest["selected_historical_mode"] = selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trees", type=int, default=250)
    parser.add_argument("--profile", choices=("flow", "context"), default="context")
    parser.add_argument("--normal-cap", type=int, default=70_000, help="Training normals per day and fold")
    parser.add_argument("--attack-cap", type=int, default=45_000, help="Training attacks per type and fold")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if min(args.trees, args.normal_cap, args.attack_cap, args.chunksize, args.jobs) < 1:
        parser.error("Require positive resource parameters")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "scope": "Historical CICIDS2017 disjoint test blocks within known captures",
                "limitations": "Test blocks can be from the same attack episode as training blocks. Shared connection and exact model-vector matches are excluded from train and calibration. Causal history uses the earlier flows of the same capture. Candidate rules and model budget were selected using the historical captures.",
                "daily_fpr_limit": DAILY_LIMIT, "attack_recall_target": ATTACK_TARGET, "block_seconds": BLOCK_US // 1_000_000,
                "web_min_history": WEB_MIN_COUNT, "scan_pair_window_seconds": SCAN_PAIR_WINDOW,
                "scan_pair_min_prior_ports": SCAN_PAIR_MIN_PORTS, "scan_source_window_seconds": SCAN_SOURCE_WINDOW,
                "scan_source_min_prior_ports": SCAN_SOURCE_MIN_PORTS, "profile": args.profile,
                "connection_identity": "per-day 5-tuple + 120s idle gap" if args.profile == "context" else "full Flow ID",
                "script_sha256": sha256(__file__), "context_sha256": sha256(Path(__file__).with_name("cicids_context.py")),
                "fit_parameters": {"trees": args.trees, "normal_cap": args.normal_cap, "attack_cap": args.attack_cap},
                "captures": {}, "folds": {}}
    path = args.output_dir / "manifest.json"
    write_json(path, manifest)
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
