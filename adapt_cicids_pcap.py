"""Дообучить сохранённую LightGBM на размеченных захватах и оценить её на отложенном трафике."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

import cicids_context as history
from cicids_all_days import counts, deduplicate_train, load_day, model_matrix
from cicids_coverage import (block_folds, calibration_cutoffs, contextual_day, development_masks,
                            sample_train_indices)
from preprocess_cicids2017_improved import DAYS
from replay_cicids_coverage import replay_capture
from replay_ids import metrics, read_labels
from train_models import probabilities, read_json, sha256, write_json
from validate_cicids_external import freeze, input_header


def capture_split(path, policy):
    split = read_json(path)
    used_digests = set(policy["archived_input_sha256"])
    used_names = set(DAYS)
    roles = {}
    for role in ("development", "control"):
        captures = []
        for item in split[role]:
            source = (path.parent / item["path"]).resolve()
            digest = sha256(source)
            if digest != item["sha256"] or digest in used_digests or source.stem in used_names:
                raise ValueError(f"Changed or repeated capture: {source}")
            if set(policy["required_columns"]) - set(input_header(source)):
                raise ValueError(f"Missing flow columns: {source}")
            used_digests.add(digest)
            used_names.add(source.stem)
            captures.append((source, digest))
        if not captures:
            raise ValueError(f"Expected a capture for {role}")
        roles[role] = captures
    return roles


def historical_data(args, archived, columns):
    days, assignments, rules = {}, {}, {}
    for number, name in enumerate(DAYS):
        path = args.historical_dir / f"{name}.csv"
        print(f"Loading archived {name}", flush=True)
        day, inventory = load_day(path, columns, args.chunksize)
        if inventory != archived["captures"][name]:
            raise ValueError(f"Archived capture changed: {path}")
        context = history.read_context(path)
        if len(context.x) != inventory["raw_rows"]:
            raise ValueError(f"History and model rows do not align: {path}")
        positions = day.positions
        assignments[name] = block_folds(context.completed_us[positions], day.feature_hash)
        rules[name] = ((context.web_history >= history.WEB_MIN_COUNT) | history.scan_alerts(context)
                       | context.large_response | context.persistent_upload)[positions]
        days[name] = contextual_day(day, context, columns, number)
    return days, assignments, rules


def development_parts(captures, columns):
    parts = {0: [], 1: []}
    inventory = {}
    for path, digest in captures:
        context = history.read_context(path)
        frame = pd.read_csv(path, usecols=columns, low_memory=False)
        x, valid = model_matrix(frame, columns)
        _, known, y = read_labels(path, "cicids2017", len(frame))
        if len(context.x) != len(frame) or sha256(path) != digest:
            raise ValueError(f"Development capture changed: {path}")
        matrix = np.column_stack((x, context.x[valid]))
        info = {"input_rows": len(frame), "unknown_label": int((~known).sum()),
                "known_unscored": int((known & ~valid).sum())}
        for label, key in ((0, "benign"), (1, "attack")):
            values = matrix[known[valid] & (y[valid] == label)]
            info[key] = len(values)
            if len(values):
                parts[label].append(values)
        inventory[path.stem] = info
    if not all(parts.values()):
        raise ValueError("Development captures must include both scored benign and scored attack flows")
    return parts, inventory


def fit(args, baseline, days, train, captures):
    used, _ = deduplicate_train(days, DAYS, train)
    sample = sample_train_indices(days, used, args.normal_cap, args.attack_cap, 42 + baseline["fold"])
    x = [days[name].x[sample[name]] for name in DAYS]
    y = [days[name].y[sample[name]] for name in DAYS]
    historical_rows = sum(len(part) for part in y)
    weights = [np.ones(len(part), dtype=np.float64) for part in y]
    external, inventory = development_parts(captures, baseline["flow_columns"])
    # Уравниваем классы и назначаем захватам одинаковый вес внутри каждого класса.
    external_weight = historical_rows * args.external_weight / (1 - args.external_weight)
    for label, parts in external.items():
        for matrix in parts:
            x.append(matrix)
            y.append(np.full(len(matrix), label, dtype=np.int8))
            weights.append(np.full(len(matrix), external_weight / (2 * len(parts) * len(matrix))))
    base = baseline["pipeline"]
    model = clone(base).set_params(n_estimators=args.rounds, learning_rate=0.05,
                                   max_delta_step=args.max_delta_step, n_jobs=args.jobs)
    start = perf_counter()
    model.fit(np.concatenate(x), np.concatenate(y), sample_weight=np.concatenate(weights), init_model=base.booster_)
    return model, {"historical_training_rows": historical_rows, "development": inventory,
                   "fit_seconds": perf_counter() - start, "base_trees": base.booster_.num_trees(),
                   "adapted_trees": model.booster_.num_trees(), "development_weight_share": args.external_weight}


def evaluation(scope, name, model, labels, known, y, available, flags):
    # Размеченные атаки без оценки считаем пропусками. Покрытие обычного трафика учитываем отдельно.
    measured = known & (available | (y == 1))
    flags = flags & available
    row = {"scope": scope, "capture": name, "model": model, "input_rows": len(y),
           "unknown_label": int((~known).sum()), "known_unscored_benign": int((known & ~available & (y == 0)).sum()),
           "known_unscored_attack": int((known & ~available & (y == 1)).sum()),
           **metrics(counts(y[measured], flags[measured]))}
    categories = []
    attack = measured & (y == 1)
    for label in np.unique(labels[attack]):
        group = attack & (labels == label)
        total, detected = int(group.sum()), int((group & flags).sum())
        categories.append({"scope": scope, "capture": name, "model": model, "category": label,
                           "attack": total, "detected": detected, "recall": detected / total})
    return row, categories


def compare(args, days, test, rules, controls, policy, variants):
    rows, categories = [], []
    fold, mode = policy["fold"], policy["mode"]
    budget = mode.removeprefix("hybrid_ml_")
    for variant, bundle in variants.items():
        for name, day in days.items():
            keep = test[name]
            threshold = bundle["thresholds"][budget]
            alerts = rules[name][keep] | (probabilities(bundle["pipeline"], day.x[keep]) >= threshold)
            complete = np.ones(keep.sum(), dtype=bool)
            row, labels = evaluation("historical_fold", name, variant, day.labels[keep], complete,
                                     day.y[keep], complete, alerts)
            rows.append(row)
            categories.extend(labels)
        for path, digest in controls:
            print(f"Scoring {path.stem} with {variant}", flush=True)
            replay = replay_capture(path, mode, {fold: bundle}, args.chunksize, historical=False)
            labels, known, y = read_labels(path, "cicids2017", len(replay.available))
            if not known.any() or sha256(path) != digest:
                raise ValueError(f"Control capture has no labels or changed: {path}")
            alerts = np.logical_or.reduce(list(replay.decisions.values()))
            row, attacks = evaluation("external_control", path.stem, variant, labels.fillna("").to_numpy(),
                                      known, y, replay.available, alerts)
            rows.append(row)
            categories.extend(attacks)
    return pd.DataFrame(rows), pd.DataFrame(categories)


def run(args, manifest):
    policy = read_json(args.policy)
    verified, bundles = freeze(args.coverage_run, policy["fold"])
    archived = read_json(args.coverage_run / "manifest.json")
    if policy != verified or not policy["mode"].startswith("hybrid_ml_") or archived["profile"] != "context":
        raise ValueError("Expected the frozen hybrid policy with flow history")
    roles = capture_split(args.split, policy)
    baseline = bundles[policy["fold"]]
    days, assignments, rules = historical_data(args, archived, baseline["flow_columns"])
    train, calibration, test, _ = development_masks(days, assignments, policy["fold"])
    model, fit_record = fit(args, baseline, days, train, roles["development"])
    thresholds = calibration_cutoffs(model, days, calibration)
    adapted = {**baseline, "pipeline": model, "thresholds": thresholds, "threshold": thresholds["0.0"]}
    adapted.pop("training_by_label", None)
    path = args.output_dir / "adapted.joblib"
    joblib.dump(adapted, path, compress=3)
    manifest.update(status="candidate_frozen", policy_sha256=sha256(args.policy), split_sha256=sha256(args.split),
                    model_sha256=sha256(path), thresholds=thresholds, fitted=fit_record,
                    general_model_alerts_enabled=thresholds[policy["mode"].removeprefix("hybrid_ml_")] <= 1.0)
    write_json(args.output_dir / "manifest.json", manifest)
    result, categories = compare(args, days, test, rules, roles["control"], policy,
                                 {"frozen": baseline, "adapted": joblib.load(path)})
    result.to_csv(args.output_dir / "metrics_by_capture.csv", index=False)
    categories.to_csv(args.output_dir / "metrics_by_attack_type.csv", index=False)
    print(result.loc[result.scope == "external_control",
                     ["capture", "model", "normal", "fp", "attack", "tp", "recall", "false_positive_rate"]]
          .to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("coverage-run", "policy", "split", "historical-dir", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--normal-cap", type=int, default=4_000)
    parser.add_argument("--attack-cap", type=int, default=1_500)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--external-weight", type=float, default=0.4)
    parser.add_argument("--max-delta-step", type=float, default=2.0,
                        help="Cap new tree updates in LightGBM, with zero for an unrestricted run")
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize, args.normal_cap, args.attack_cap, args.rounds) < 1:
        parser.error("Resource limits and boosting rounds must be positive")
    if not 0 < args.external_weight < 1:
        parser.error("The development weight must be between zero and one")
    if not np.isfinite(args.max_delta_step) or args.max_delta_step < 0:
        parser.error("The tree update limit must be finite and nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "manifest.json"
    manifest = {"status": "running", "parameters": vars(args), "script_sha256": sha256(__file__)}
    write_json(manifest_path, manifest)
    try:
        with threadpool_limits(limits=args.jobs):
            run(args, manifest)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(manifest_path, manifest)
        raise
    manifest["status"] = "completed"
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
