"""Обучить модель на известных семействах ботнетов и оценить её на отдельных записях."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

import botnet_robust as robust
from train_models import read_json, sha256, write_json

TARGET_FPR = 0.001
MIN_RECALL = 0.5
CALIBRATION = ("08", "12")
PROFILES = ("flow_extended", "history_multiscale", "history_recent_evidence",
            "history_sustained_evidence", "history_extra_trees",
            "hard_normal_flows", "hard_normal_recent_evidence")


def load_plan(path):
    plan = read_json(path)
    ids = [row["capture"] for row in plan]
    if len(set(ids)) != len(ids) or not all(i.isascii() and i.isdecimal() for i in ids):
        raise ValueError("Every capture needs a unique numeric ID")
    parts = {split: [row for row in plan if row["split"] == split] for split in ("development", "holdout")}
    if sum(map(len, parts.values())) != len(plan) or not all(parts.values()):
        raise ValueError("The plan must contain development and holdout captures")
    groups = {split: robust.by_family(rows) for split, rows in parts.items()}
    if not groups["holdout"].keys() <= groups["development"].keys():
        raise ValueError("The holdout must use new captures of families in development")
    return parts


def hard_normal_fit(fit_ids, frames, jobs):
    """Повысить вес обычных потоков, которые получили высокую оценку на моделях из других захватов."""
    parts = []
    weights = []
    for offset in range(3):
        held = fit_ids[offset::3]
        remaining = [cap for cap in fit_ids if cap not in held]
        base = robust.fit("history_multiscale", remaining, frames, jobs)
        for cap in held:
            frame = frames[cap].loc[frames[cap]["target"] >= 0]
            y = frame["target"].to_numpy()
            x = frame[list(robust.FEATURES)]
            scores = base["model"].predict_proba(x)[:, 1]
            normal = y == 0
            negative_scores = scores[normal]
            high, highest = np.quantile(negative_scores, [0.95, 0.99])
            weight = np.ones(len(y), dtype=np.float64)
            weight[normal & (scores >= high)] = 5
            weight[normal & (scores >= highest)] = 15
            for class_id in (0, 1):
                subset = y == class_id
                weight[subset] /= weight[subset].sum()
            weights.append(weight)
            parts.append(frame)
    train = pd.concat(parts, ignore_index=True)
    all_weights = np.concatenate(weights) * (len(train) / (2 * len(fit_ids)))
    model = LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31,
                           min_child_samples=35, reg_lambda=3, n_jobs=jobs,
                           random_state=42, deterministic=True, force_col_wise=True, verbosity=-1)
    features = list(robust.FEATURES)
    model.fit(train[features], train["target"], sample_weight=all_weights)
    return {"features": features, "algorithm": "gbm", "model": model}


def candidates(fit_ids, frames, jobs):
    for profile in PROFILES:
        if not profile.startswith("hard_normal_"):
            yield profile, robust.fit(profile, fit_ids, frames, jobs)
    base = hard_normal_fit(fit_ids, frames, jobs)
    yield "hard_normal_flows", {**base, "profile": "history_multiscale"}
    yield "hard_normal_recent_evidence", {**base, "profile": "history_recent_evidence"}


def develop(args, plan):
    directory = args.run_dir
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {directory}")
    records = {row["capture"]: row for row in plan["development"]}
    fit_ids = [cap for cap in records if cap not in CALIBRATION]
    if not set(CALIBRATION).issubset(records):
        raise ValueError("Both calibration captures must be in development")
    family_count = pd.Series([records[cap]["family"] for cap in fit_ids]).value_counts()
    folds = [cap for cap in fit_ids if family_count[records[cap]["family"]] > 1]
    if len(fit_ids) < 5 or len(folds) < 2:
        raise ValueError("Need several training captures and repeated families")

    frames, counts = robust.prepare(plan["development"], args.input_dir)
    results = []
    for held in folds:
        train = [cap for cap in fit_ids if cap != held]
        for name, bundle in candidates(train, frames, args.jobs):
            threshold, _ = robust.calibrate(bundle, CALIBRATION, frames, TARGET_FPR)
            [row] = robust.observations(bundle, [held], frames, records, "dev", threshold)
            results.append({**row, "variant": name})
        print(f"Recording validation complete: {held} ({records[held]['family']})", flush=True)
    table = pd.DataFrame(results)
    table.to_csv(directory / "development.csv", index=False)
    ranking = robust.rank_profiles(table, TARGET_FPR, MIN_RECALL)
    ranking.to_csv(directory / "candidate_ranking.csv", index=False)
    print(ranking.to_string(index=False), flush=True)
    winner = ranking.iloc[0]["variant"]
    if winner.startswith("hard_normal_"):
        base = hard_normal_fit(fit_ids, frames, args.jobs)
        bundle = {**base, "profile": ("history_recent_evidence" if "evidence" in winner
                                      else "history_multiscale")}
    else:
        bundle = robust.fit(winner, fit_ids, frames, args.jobs)
    threshold, calibration = robust.calibrate(bundle, CALIBRATION, frames, TARGET_FPR)
    bundle.update(threshold=threshold, selected_variant=winner)
    joblib.dump(bundle, directory / "model.joblib", compress=3)
    pd.DataFrame(robust.observations(bundle, CALIBRATION, frames, records, "calibration", threshold)).to_csv(
        directory / "calibration.csv", index=False)
    write_json(directory / "frozen.json", {"profile": winner, "threshold": threshold,
        "target_fpr": TARGET_FPR, "min_recall": MIN_RECALL, "model_sha256": sha256(directory / "model.joblib"),
        "code_sha256": sha256(__file__), "features_code_sha256": sha256(robust.__file__),
        "plan_sha256": sha256(args.sources), "development": counts, "train_captures": fit_ids,
        "calibration": calibration, "holdout": plan["holdout"]})
    print(f"Frozen: {winner}. New recordings remain unopened.", flush=True)


def evaluate(args, plan):
    directory = args.run_dir
    frozen = read_json(directory / "frozen.json")
    if (directory / "holdout.csv").exists():
        raise FileExistsError("This candidate already has holdout results")
    for name, path in {"model_sha256": directory / "model.joblib", "plan_sha256": args.sources,
                       "code_sha256": __file__, "features_code_sha256": robust.__file__}.items():
        if sha256(path) != frozen[name]:
            raise ValueError(f"File changed after freezing: {path}")
    bundle = joblib.load(directory / "model.joblib")
    records = {row["capture"]: row for row in plan["holdout"]}
    frames, counts = robust.prepare(plan["holdout"], args.input_dir)
    test = pd.DataFrame(robust.observations(bundle, records, frames, records, "holdout", frozen["threshold"]))
    test["variant"] = frozen["profile"]
    test["acceptance_passed"] = (test["recall"].ge(frozen["min_recall"])
                                 & test["false_positive_rate"].le(frozen["target_fpr"]))
    test.to_csv(directory / "holdout.csv", index=False)
    write_json(directory / "holdout_manifest.json", {"passed": bool(test["acceptance_passed"].all()),
        "frozen_sha256": sha256(directory / "frozen.json"), "captures": counts})
    print(test[["capture", "family", "detected", "botnet", "recall", "false_alerts", "normal",
                "false_positive_rate", "average_precision", "acceptance_passed"]].to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "evaluate"))
    parser.add_argument("--input-dir", type=Path, default=Path("data_ctu13"))
    parser.add_argument("--sources", type=Path, default=Path("botnet_recording_sources.json"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/botnet_known_families"))
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("Require positive jobs")
    with threadpool_limits(limits=args.jobs):
        action = develop if args.stage == "develop" else evaluate
        action(args, load_plan(args.sources))


if __name__ == "__main__":
    main()
