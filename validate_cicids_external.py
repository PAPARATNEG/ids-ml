"""Проверить совместимость входа и оценить сохранённую IDS на отдельных CSV."""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cicids_context as history
from cic_cross_dataset import ALIASES
from cicids_all_days import counts
from cicids_coverage import ATTACK_TARGET, DAILY_LIMIT, FOLDS
from replay_cicids_coverage import load_run, replay_capture
from replay_ids import metrics
from train_models import read_json, sha256, write_json
from preprocess_cicids2017_improved import label_to_binary


def freeze(run_path, fold):
    manifest, mode, bundles = load_run(run_path, fold)
    bundle = bundles[fold]
    report_path = run_path / "metrics_by_attack_type.csv"
    report = pd.read_csv(report_path, usecols=["mode", "category"])
    types = sorted(report.loc[report["mode"] == mode, "category"].unique())
    required = list(dict.fromkeys([*bundle["flow_columns"], *history.INPUT_COLUMNS, "Label"]))
    if not types:
        raise ValueError("The archived run has no labeled attack categories")
    policy = {"mode": mode, "fold": fold, "archive_manifest_sha256": sha256(run_path / "manifest.json"),
              "model_sha256": manifest["folds"][str(fold)]["model_sha256"],
              "history_script_sha256": manifest["context_sha256"], "category_report_sha256": sha256(report_path),
              "model_thresholds": bundle["thresholds"], "required_columns": required, "expected_attack_types": types,
              "daily_false_positive_limit": DAILY_LIMIT, "per_type_recall_target": ATTACK_TARGET,
              "archived_input_sha256": sorted(row["sha256"] for row in manifest["captures"].values())}
    return policy, bundles


def input_header(path):
    if path.suffix.casefold() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [entry for entry in archive.infolist() if not entry.is_dir()]
            if len(members) != 1 or not members[0].filename.lower().endswith(".csv"):
                raise ValueError(f"Expected a ZIP containing one CSV: {path}")
            with archive.open(members[0]) as member, io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
                return next(csv.reader(stream), [])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream), [])


def inspect_input(path, policy, split_counts):
    cols = input_header(path)
    digest = sha256(path)
    missing = [field for field in policy["required_columns"] if field not in cols]
    available = {name.strip().casefold() for name in cols}
    alternatives = {name: ALIASES.get(name, name) for name in missing
                    if ALIASES.get(name, name).casefold() in available}
    absent = [name for name in missing if name not in alternatives]
    if digest in policy["archived_input_sha256"]:
        status = "archived_input"
    elif not cols or len(set(cols)) != len(cols):
        status = "invalid_header"
    elif missing:
        status = "incompatible_schema"
    else:
        status = "compatible_header"
    return {"input": str(path.resolve()), "sha256": digest, "status": status, "missing_exact_columns": missing,
            "possible_aliases": alternatives, "missing_after_header_alias_check": absent,
            "model_splits_using_absent_fields": {name: split_counts[name] for name in absent if name in split_counts}}


def audit_capture(path, result):
    audit = pd.read_csv(path, usecols=["Timestamp", "Label"], dtype="string", low_memory=False)
    if len(audit) != len(result.available):
        raise RuntimeError(f"Audit rows do not align with predictions: {path}")
    labels, _, excluded, y = label_to_binary(audit["Label"], "exclude")
    dates = pd.to_datetime(audit["Timestamp"], format="mixed", errors="coerce").dt.strftime("%Y-%m-%d")
    known = ~excluded
    predicted = np.logical_or.reduce(list(result.decisions.values()))
    # Неоценённые размеченные атаки считаем пропусками. Покрытие обычного трафика приводим отдельно.
    predicted &= result.available
    daily = []
    for day in sorted(dates[known].dropna().unique()):
        day_mask = dates.eq(day).fillna(False).to_numpy(dtype=bool)
        rows = known & day_mask
        evaluated = rows & result.available
        row = metrics(counts(y[evaluated], predicted[evaluated]))
        missing = int((rows & ~result.available).sum())
        daily.append({"capture": path.stem, "date": day, **row, "known_unscored": missing,
                      "fp_limit": math.floor(row["normal"] * DAILY_LIMIT), "within_limit": bool(
                          row["normal"] and row["fp"] <= math.floor(row["normal"] * DAILY_LIMIT))})
    categories = []
    positive = known & (y == 1)
    for name in sorted(labels[positive].unique()):
        rows = positive & labels.eq(name).fillna(False).to_numpy(dtype=bool)
        total, detected = int(rows.sum()), int((rows & predicted).sum())
        categories.append({"category": name, "attack": total, "detected": detected, "missed": total - detected})
    info = {"known_without_date": int((known & dates.isna().to_numpy()).sum()),
            "known_unscored": int((known & ~result.available).sum())}
    return daily, categories, info


def run(args):
    policy, bundles = freeze(args.coverage_run, args.fold)
    if args.policy and read_json(args.policy) != policy:
        raise ValueError("The archive configuration differs from the frozen policy")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "frozen_policy.json", policy)
    bundle = bundles[args.fold]
    importances = bundle["pipeline"].booster_.feature_importance(importance_type="split")
    split_counts = dict(zip(bundle["feature_columns"], map(int, importances)))
    inputs, days, categories = [], [], []
    seen = set()
    for path in args.input:
        record = inspect_input(path, policy, split_counts)
        if record["sha256"] in seen:
            record["status"] = "duplicate_input"
        seen.add(record["sha256"])
        if record["status"] == "compatible_header" and not args.inventory_only:
            print(f"Auditing {path.name} with frozen model {args.fold}", flush=True)
            replay = replay_capture(path, policy["mode"], bundles, args.chunksize, historical=False)
            daily, labels, info = audit_capture(path, replay)
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Capture changed during the audit: {path}")
            record.update(status="audited", **info)
            days.extend(daily)
            categories.extend(labels)
        inputs.append(record)
    write_json(args.output_dir / "input_inventory.json", inputs)
    missing = set(policy["expected_attack_types"])
    if categories:
        table = pd.DataFrame(categories).groupby("category", as_index=False).sum(numeric_only=True)
        table["recall"] = table["detected"] / table["attack"]
        table["meets_target"] = table["recall"] >= ATTACK_TARGET
        table.to_csv(args.output_dir / "metrics_by_attack_type.csv", index=False)
        missing.difference_update(table["category"])
    else:
        table = pd.DataFrame(columns=["category", "meets_target"])
    if days:
        pd.DataFrame(days).to_csv(args.output_dir / "metrics_by_capture_day.csv", index=False)
    audited = [item for item in inputs if item["status"] == "audited"]
    failed = any(row["normal"] > 0 and not row["within_limit"] for row in days) or (
        not table.loc[table["category"].isin(policy["expected_attack_types"]), "meets_target"].all())
    insufficient = (not audited or not days or bool(missing) or any(row["normal"] == 0 for row in days)
                    or any(row["known_unscored"] or row["known_without_date"] for row in audited))
    conclusion = "thresholds_exceeded" if failed else ("insufficient_evidence" if insufficient else "targets_met")
    result = {"status": conclusion, "files_examined": len(inputs), "files_audited": len(audited),
              "missing_attack_types": sorted(missing), "policy_sha256": sha256(args.output_dir / "frozen_policy.json"),
              "scope": "Independent acceptance also depends on the provenance and completeness of the supplied recordings"}
    write_json(args.output_dir / "result.json", result)
    print(f"{conclusion}: {len(audited)} of {len(inputs)} files scored", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-run", type=Path, default=Path("runs/cicids_coverage_final"))
    parser.add_argument("--fold", type=int, choices=range(FOLDS), default=0)
    parser.add_argument("--policy", type=Path, help="Verify the previously frozen policy before evaluation")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--inventory-only", action="store_true", help="Inspect columns and hashes without scoring")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.chunksize < 1 or args.jobs < 1:
        parser.error("Require positive jobs and chunk size")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
