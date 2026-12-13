"""Применить сохранённую политику CICIDS к завершённым потокам без чтения меток."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cicids_context as history
from cicids_all_days import model_matrix
from cicids_coverage import FOLDS, block_folds
from replay_ids import Replay, evaluate, read_labels
from train_models import probabilities, read_json, sha256, write_json


def load_run(folder, fold):
    manifest = read_json(folder / "manifest.json")
    if manifest["status"] != "completed" or manifest["context_sha256"] != sha256(history.__file__):
        raise ValueError("The coverage run is incomplete or uses a different context definition")
    selected = manifest["selected_historical_mode"]
    if not selected:
        raise ValueError("No mode met the historical daily false-alert limit")
    bundles = {}
    for number in (range(FOLDS) if fold is None else [fold]):
        path = folder / "models" / f"fold_{number}.joblib"
        record = manifest["folds"][str(number)]
        if sha256(path) != record["model_sha256"]:
            raise ValueError(f"Model differs from the verified artifact: {path}")
        bundle = joblib.load(path)
        flow_columns = bundle["flow_columns"]
        expected = [*flow_columns, *history.FEATURES] if manifest["profile"] == "context" else flow_columns
        if (len(flow_columns) != 82 or len(set(flow_columns)) != 82 or bundle["fold"] != number
                or expected != bundle["feature_columns"] or expected != manifest["features"]
                or bundle["thresholds"] != record["thresholds"]):
            raise ValueError(f"Inconsistent model schema or threshold: {path}")
        bundles[number] = bundle
    return manifest, selected, bundles


def replay_capture(path, selected, bundles, chunksize, historical):
    context = history.read_context(path)
    bundle = next(iter(bundles.values()))
    flow_columns = bundle["flow_columns"]
    with_context = len(bundle["feature_columns"]) != len(flow_columns)
    general_score = np.full(len(context.x), np.nan, dtype=np.float64)
    general = np.zeros(len(context.x), dtype=bool)
    available = np.zeros(len(context.x), dtype=bool)
    budget = selected.removeprefix("hybrid_ml_") if selected.startswith("hybrid_ml_") else None
    processed = 0
    for frame in pd.read_csv(path, usecols=flow_columns, chunksize=chunksize, low_memory=False):
        x, valid = model_matrix(frame, flow_columns)
        rows = frame.index.to_numpy(dtype=np.int64)[valid]
        available[rows] = True
        processed += len(frame)
        if budget is None or not len(x):
            continue
        if historical:
            signatures = pd.util.hash_pandas_object(pd.DataFrame(x, columns=flow_columns), index=False).to_numpy(
                dtype=np.uint64)
            assigned = block_folds(context.completed_us[rows], signatures)
        else:
            assigned = np.full(len(rows), bundle["fold"], dtype=np.int8)
        matrix = np.column_stack((x, context.x[rows])) if with_context else x
        for number, candidate in bundles.items():
            select = assigned == number
            if not select.any():
                continue
            scored = probabilities(candidate["pipeline"], matrix[select])
            general_score[rows[select]] = scored
            general[rows[select]] = scored >= candidate["thresholds"][budget]
    if processed != len(context.x) or (budget is not None and not np.isfinite(general_score[available]).all()):
        raise RuntimeError(f"Input and scoring rows do not align: {path}")

    flags = {"web_burst": available & (context.web_history >= history.WEB_MIN_COUNT)}
    if selected != "web_60s":
        flags["portscan"] = available & history.scan_alerts(context)
    if selected == "network_rules" or budget is not None:
        flags.update(large_response=available & context.large_response,
                     persistent_upload=available & context.persistent_upload)
    if budget is not None:
        flags["general"] = general
    alerted = np.flatnonzero(np.logical_or.reduce(list(flags.values())))
    alert_rows = pd.DataFrame({"row_index": alerted,
        "flow_completed": context.completed_us[alerted].view("datetime64[us]"),
        "general_score": general_score[alerted], **{name + "_alert": value[alerted] for name, value in flags.items()}})
    return Replay(available, flags, alert_rows, {"input_rows": processed, "scored_rows": int(available.sum())})


def attempted_sensitivity(capture, result, labels, known, y):
    attempted = labels.str.contains("Attempted", case=False, regex=False, na=False).to_numpy(dtype=bool)
    normal = result.available & known & (y == 0)
    attempted &= result.available
    predicted = np.logical_or.reduce(list(result.decisions.values()))
    n_normal, n_attempted = int(normal.sum()), int(attempted.sum())
    benign_alerts, attempted_alerts = int((predicted & normal).sum()), int((predicted & attempted).sum())
    total = n_normal + n_attempted
    return {"day": capture, "benign": n_normal, "benign_alerts": benign_alerts, "attempted": n_attempted,
            "attempted_alerts": attempted_alerts, "false_positive_rate_if_attempted_is_benign":
                (benign_alerts + attempted_alerts) / total if total else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--coverage-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--historical", action="store_true", help="Use the held-out model per block on hash-verified input")
    parser.add_argument("--fold", type=int, choices=range(FOLDS), help="Explicit candidate model for an unlabeled new capture")
    parser.add_argument("--audit", action="store_true", help="Calculate metrics after replay from the Label column")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.historical == (args.fold is not None) or min(args.chunksize, args.jobs) < 1:
        parser.error("Require exactly one of --historical or --fold and positive resource parameters")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    run, selected, bundles = load_run(args.coverage_run, args.fold)
    sources = [sha256(path) for path in args.input]
    if len(set(sources)) != len(sources) or len({path.stem for path in args.input}) != len(args.input):
        raise ValueError("Input captures must be distinct by name and content")
    if args.historical:
        verify = {day: item["sha256"] for day, item in run["captures"].items()}
        if any(verify.get(path.stem) != digest for path, digest in zip(args.input, sources)):
            raise ValueError("Historical replay requires exactly the archived capture contents")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "selected_mode": selected, "historical": args.historical, "fold": args.fold,
                "coverage_manifest_sha256": sha256(args.coverage_run / "manifest.json"),
                "script_sha256": sha256(__file__), "captures": {}}
    status_path = args.output_dir / "manifest.json"
    write_json(status_path, manifest)
    try:
        daily, by_attack, sensitivity, journals = [], [], [], []
        with threadpool_limits(limits=args.jobs):
            for path, digest in zip(args.input, sources):
                print(f"Replaying {path.name} with {selected}", flush=True)
                result = replay_capture(path, selected, bundles, args.chunksize, args.historical)
                if sha256(path) != digest:
                    raise ValueError(f"Capture changed during replay: {path}")
                result.alerts.insert(0, "capture", path.stem)
                journals.append(result.alerts)
                manifest["captures"][path.stem] = {"path": str(path.resolve()), "sha256": digest,
                                                    **result.metadata, "alert_rows": len(result.alerts)}
                if args.audit:
                    labels = read_labels(path, "cicids2017", len(result.available))
                    rows, groups = evaluate(path.stem, "cicids2017", result, *labels)
                    daily.extend(rows)
                    by_attack.extend(groups)
                    sensitivity.append(attempted_sensitivity(path.stem, result, *labels))
        pd.concat(journals, ignore_index=True).to_csv(args.output_dir / "alerts.csv", index=False)
        if args.audit:
            pd.DataFrame(daily).to_csv(args.output_dir / "metrics_by_capture.csv", index=False)
            pd.DataFrame(by_attack).to_csv(args.output_dir / "metrics_by_attack_type.csv", index=False)
            pd.DataFrame(sensitivity).to_csv(args.output_dir / "attempted_label_sensitivity.csv", index=False)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(status_path, manifest)


if __name__ == "__main__":
    main()
