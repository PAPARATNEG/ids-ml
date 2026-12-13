"""Сформировать общий журнал офлайн-IDS по CSV CICIDS и выгрузкам потоков Argus."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cic_web_burst as web
import run_botnet_ids as botnet
from cic_cross_dataset import CORE_2017
from cic_traffic_history import earlier_counts
from cicids_all_days import counts, rates
from preprocess_cicids2017_improved import DAYS, label_to_binary
from train_models import probabilities, read_json, sha256, write_json

DETECTORS = ("general", "web_burst", "botnet")
ALERT_FLAGS = tuple(f"{name}_alert" for name in DETECTORS)
METADATA = ("Timestamp", "Src IP", "Dst IP", "Dst Port")
RATE_FIELDS = ("Flow Bytes/s", "Flow Packets/s")
EPISODE_SECONDS = 60
REPLAY_SCORES = ("general_score", "web_history_count", "botnet_flow_score", "botnet_context_score")


@dataclass
class Replay:
    available: np.ndarray
    decisions: dict[str, np.ndarray]
    alerts: pd.DataFrame
    metadata: dict


@dataclass
class CicidsScores:
    general: np.ndarray
    history: dict[int, np.ndarray]
    web_destination_port: np.ndarray
    flow_completed: np.ndarray
    source: np.ndarray


@dataclass(frozen=True)
class WebOnlyPolicy:
    window_seconds: int
    minimum_history_count: int
    destination_port: int | None


@dataclass
class CapturePlan:
    name: str
    path: Path
    kind: str
    bundle: dict | None
    web_cut: float | None
    web_reference_days: list[str]
    model_sha256: str
    input_sha256: str
    heldout_verified: bool = False


def header(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        names = next(csv.reader(stream), [])
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Empty or duplicate header: {path}")
    return set(names)


def use_bundle(path):
    bundle = joblib.load(path)
    features = bundle["feature_columns"]
    if len(features) != 82 or len(set(features)) != 82 or not set([*CORE_2017, *RATE_FIELDS]) <= set(features):
        raise ValueError(f"Expected a saved CICIDS 82-feature classifier: {path}")
    if not np.isfinite(bundle["threshold"]) or not 0 <= bundle["threshold"] <= np.nextafter(1.0, np.inf):
        raise ValueError(f"Invalid classifier threshold: {path}")
    return bundle


def default_web_threshold(policy):
    order = policy["feature_order"]
    if (policy["primary_rule"] != web.PRIMARY or tuple(policy["web_ports"]) != web.WEB_PORTS
            or tuple(order) != web.FEATURES or tuple(policy["window_seconds"]) != web.WINDOWS):
        raise ValueError("The saved web rule has a different feature or window definition")
    cutoff = float(policy["thresholds"][str(policy["primary_calibration_budget"])]["individual"][order.index(web.PRIMARY)])
    if not np.isfinite(cutoff) or cutoff < 1:
        raise ValueError("Invalid web history threshold")
    return cutoff


def use_web_only_policy(document):
    policy = WebOnlyPolicy(**document["web_rule"])
    if (document.get("general_score_use") != "annotation_only"
            or type(policy.window_seconds) is not int or policy.window_seconds not in web.WINDOWS
            or type(policy.minimum_history_count) is not int or policy.minimum_history_count < 1
            or (policy.destination_port is not None and
                (type(policy.destination_port) is not int or policy.destination_port not in web.WEB_PORTS))):
        raise ValueError("Invalid CICIDS web-only policy")
    return policy


def score_cicids(path, bundle, chunksize, windows=(30,)):
    """Оценить потоки в порядке входных строк без обращения к меткам."""
    features = bundle["feature_columns"]
    core_columns = [features.index(name) for name in CORE_2017]
    rate_columns = [features.index(name) for name in RATE_FIELDS]
    general_scores, web_indexes, web_ports, times, keys, completion, sources = [], [], [], [], [], [], []
    size = 0
    date_na = np.datetime64("NaT", "us").view(np.int64)
    dtypes = dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string")
    for frame in pd.read_csv(path, usecols=[*features, *METADATA], dtype=dtypes,
                             chunksize=chunksize, low_memory=False):
        numeric = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        valid = (np.isfinite(numeric) & (np.abs(numeric) <= np.finfo(np.float32).max)).all(axis=1)
        scores = np.full(len(frame), np.nan, dtype=np.float64)
        if valid.any():
            x = np.ascontiguousarray(numeric[valid], dtype=np.float32)
            x[x == 0] = 0
            scores[valid] = probabilities(bundle["pipeline"], x)
        general_scores.append(scores)
        timestamp = pd.to_datetime(frame["Timestamp"], format="mixed", errors="coerce")
        date_valid = timestamp.notna().to_numpy()
        raw = numeric[:, core_columns]
        valid_core = (date_valid & np.isfinite(raw).all(axis=1) & (raw >= 0).all(axis=1)
                      & (raw <= 1e15).all(axis=1) & (raw[:, 0] <= 255)
                      & np.isfinite(numeric[:, rate_columns]).all(axis=1))
        completed = np.full(len(frame), date_na, dtype=np.int64)
        stamp = timestamp.to_numpy(dtype="datetime64[us]").view(np.int64)
        completed[valid_core] = stamp[valid_core] + np.rint(raw[valid_core, 1]).astype(np.int64)
        completion.append(completed)
        src = frame["Src IP"].fillna("").str.strip()
        dst = frame["Dst IP"].fillna("").str.strip()
        sources.append(src.to_numpy())
        port = pd.to_numeric(frame["Dst Port"], errors="coerce").to_numpy(dtype=np.float64)
        web_mask = (valid_core & (raw[:, 0] == 6) & np.isin(port, web.WEB_PORTS)
                    & src.ne("").to_numpy() & dst.ne("").to_numpy())
        positions = np.flatnonzero(web_mask)
        if len(positions):
            web_indexes.append(size + positions)
            web_ports.append(port[positions].astype(np.uint16))
            times.append(completed[positions] // 1_000_000)
            _, _, pair_keys = web.shape_keys(frame.iloc[positions], raw[positions], port[positions])
            keys.append(pair_keys)
        size += len(frame)
    if not size:
        raise ValueError(f"Empty CICIDS capture: {path}")
    history = {window: np.full(size, np.nan, dtype=np.float64) for window in windows}
    destination_port = np.zeros(size, dtype=np.uint16)
    if web_indexes:
        points = np.concatenate(web_indexes)
        destination_port[points] = np.concatenate(web_ports)
        counts_by_window = earlier_counts(np.concatenate(times), np.concatenate(keys), np.arange(len(points)), windows)
        for column, window in enumerate(windows):
            history[window][points] = counts_by_window[:, column]
    return CicidsScores(np.concatenate(general_scores), history, destination_port,
                        np.concatenate(completion).view("datetime64[us]"), np.concatenate(sources))


def cicids_replay(path, bundle, web_cut, chunksize, *, web_only=None):
    start = perf_counter()
    window = web_only.window_seconds if web_only else 30
    if web_only:
        web_cut = web_only.minimum_history_count
    general_cut = None if web_only else bundle["threshold"]
    scores = score_cicids(path, bundle, chunksize, (window,))
    general, history = scores.general, scores.history[window]
    web_eligible = np.isfinite(history)
    web_alert = history >= web_cut
    if web_only and web_only.destination_port is not None:
        web_alert &= scores.web_destination_port == web_only.destination_port
    general_alert = general >= general_cut if general_cut is not None else np.zeros(len(general), dtype=bool)
    decisions = {"general": general_alert, "web_burst": web_alert}
    alert_rows = np.flatnonzero(decisions["general"] | decisions["web_burst"])
    alerts = pd.DataFrame({"row_index": alert_rows,
        "flow_completed": scores.flow_completed[alert_rows],
        "source": scores.source[alert_rows], "general_score": general[alert_rows],
        "general_alert": decisions["general"][alert_rows],
        "web_history_count": history[alert_rows],
        "web_burst_alert": decisions["web_burst"][alert_rows]})
    available = np.isfinite(general) | web_eligible
    return Replay(available, decisions, alerts, {"input_rows": len(general), "general_scored": int(np.isfinite(general).sum()),
                  "web_window_seconds": window, "web_in_scope": int(web_eligible.sum()), "thresholds": {"general": general_cut,
                  "web_burst": web_cut}, "replay_seconds": perf_counter() - start})


def argus_replay(path, args, folder):
    # Переиспользуем расчёт признаков Argus, проверку порогов и оценку модели.
    with TemporaryDirectory(prefix="argus-", dir=folder) as temp:
        output = Path(temp)
        botnet.replay(SimpleNamespace(input=path, output_dir=output, model=args.botnet_model,
                                     policy=args.botnet_policy, jobs=args.jobs, chunksize=args.chunksize))
        summary = read_json(output / "replay.json")
        alerts = pd.read_csv(output / "alerts.csv", dtype={"source": "string"}).rename(
            columns={"flow_score": "botnet_flow_score", "context_score": "botnet_context_score"})
        alerts["botnet_alert"] = True
        with np.load(output / "scores.npz", allow_pickle=False) as scores:
            index = scores["row_index"]
        available = np.zeros(summary["input_rows"], dtype=bool)
        decision = available.copy()
        available[index] = True
        decision[alerts["row_index"].to_numpy(dtype=np.int64)] = True
    return Replay(available, {"botnet": decision}, alerts, summary)


def attach_episodes(alerts, capture):
    alerts = alerts.copy()
    alerts["flow_completed"] = pd.to_datetime(alerts["flow_completed"], format="mixed")
    alerts["source"] = alerts["source"].fillna("").astype("string")
    alerts = alerts.sort_values(["flow_completed", "row_index"], kind="stable")
    alerts.insert(0, "capture", capture)
    for flag in ALERT_FLAGS:
        if flag not in alerts:
            alerts[flag] = False
    for score in REPLAY_SCORES:
        if score not in alerts:
            alerts[score] = np.nan
    gaps = alerts.groupby("source", sort=False)["flow_completed"].diff()
    starts = gaps.isna() | (gaps > pd.Timedelta(seconds=EPISODE_SECONDS)) | alerts["source"].eq("")
    per_sender = starts.groupby(alerts["source"], sort=False).cumsum()
    key = pd.MultiIndex.from_arrays([alerts["source"], per_sender])
    alerts["episode"] = pd.factorize(key, sort=False)[0] + 1
    alerts["detectors"] = ["|".join(name for name, fired in zip(DETECTORS, row) if fired)
                            for row in alerts[list(ALERT_FLAGS)].itertuples(index=False, name=None)]
    return alerts[["capture", "row_index", "flow_completed", "source", "episode", "detectors", *ALERT_FLAGS, *REPLAY_SCORES]]


def read_labels(path, kind, expected):
    labels = pd.read_csv(path, usecols=["Label"], dtype={"Label": "category"})["Label"]
    if len(labels) != expected:
        raise ValueError(f"Label and prediction rows are out of alignment: {path}")
    if kind == "cicids2017":
        original, _, excluded, target = label_to_binary(labels, "exclude")
        return original, ~excluded, target
    original = labels.astype("string").fillna("").str.strip().str.lower().str.removeprefix("flow=")
    normal = original.str.match(r"^from-normal(?:-|$)").to_numpy(dtype=bool)
    attack = original.str.match(r"^from-botnet(?:-|$)").to_numpy(dtype=bool)
    return pd.Series(np.where(attack, "Botnet", "BENIGN")), normal | attack, attack.astype(np.int8)


def metrics(confusion):
    total = sum(confusion.values())
    return {**confusion, **rates(confusion), "evaluated_rows": total,
            "accuracy": (confusion["tp"] + confusion["tn"]) / total if total else None}


def evaluate(capture, kind, replay, labels, known, y):
    combined = np.logical_or.reduce(list(replay.decisions.values()))
    decisions = {"combined": combined, **replay.decisions}
    return evaluate_decisions(capture, kind, replay.available, decisions, labels, known, y)


def evaluate_decisions(capture, kind, available, decisions, labels, known, y):
    measure = known & available
    positive = measure & (y == 1)
    summaries, categories = [], []
    for name, pred in decisions.items():
        confusion = counts(y[measure], pred[measure])
        summaries.append({"capture": capture, "format": kind, "decision": name, **metrics(confusion),
                          "alerts_outside_known_labels": int((pred & ~known).sum()),
                          "known_rows_unscored": int((known & ~available).sum())})
        values = pd.DataFrame({"category": labels[positive], "detected": pred[positive]})
        for label, totals in values.groupby("category", sort=True)["detected"].agg(total="size", hit="sum").iterrows():
            total, hit = int(totals["total"]), int(totals["hit"])
            categories.append({"capture": capture, "format": kind, "decision": name, "category": label,
                               "attack": total, "detected": hit, "missed": total - hit, "recall": hit / total})
    return summaries, categories


def replay_batch(args, folder, metadata):
    plans = []
    web_policy = None
    web_only_document = read_json(args.web_only_policy) if args.web_only_policy else None
    web_only = use_web_only_policy(web_only_document) if web_only_document is not None else None
    if web_only:
        metadata["cicids_web_only_policy"] = {"path": str(args.web_only_policy.resolve()),
            "sha256": sha256(args.web_only_policy), "selected_mode": web_only_document.get("selected_mode"),
            "web_rule": web_only_document["web_rule"], "general_score_use": "annotation_only"}
    if args.cicids_dir:
        folds = read_json(args.folds / "manifest.json")
        if folds["status"] != "completed":
            raise ValueError("The historical CICIDS models are incomplete")
        if not web_only:
            web_policy = read_json(args.web_policy)
            expected_cut = default_web_threshold(web_policy)
            reference = {name: web.capture_frame(args.cicids_dir / f"{name}.csv", 2017, "normal", folds["features"],
                                                 args.chunksize) for name in web.REFERENCE}
            if {name: value.meta["sha256"] for name, value in reference.items()} != {
                    name: row["sha256"] for name, row in web_policy["reference"].items()}:
                raise ValueError("CICIDS web reference files differ from the historical originals")
        index = web.FEATURES.index(web.PRIMARY)
        for day in DAYS:
            raw = args.cicids_dir / f"{day}.csv"
            model_path = args.folds / "models" / f"{day}.joblib"
            artifact = folds["folds"][day]
            if artifact["model_sha256"] != sha256(model_path) or folds["days"][day]["sha256"] != sha256(raw):
                raise ValueError(f"Historical model or capture changed: {day}")
            bundle = use_bundle(model_path)
            if day in bundle["train_days"] or day == bundle["validation_day"] or bundle["test_day"] != day:
                raise ValueError(f"The classifier is not a held-out model for {day}")
            if web_only:
                cutoff, calibration_days = None, []
            else:
                calibration = {name: values for name, values in reference.items() if name != day}
                thresholds, _ = web.calibrate(list(calibration.values()), web_policy["primary_calibration_budget"])
                cutoff = float(thresholds[index])
                if day not in reference and cutoff != expected_cut:
                    raise ValueError("Recomputed web threshold differs from the frozen threshold")
                calibration_days = list(calibration)
            plans.append(CapturePlan(f"cicids2017/{day}", raw, "cicids2017", bundle, cutoff, calibration_days,
                                     artifact["model_sha256"], folds["days"][day]["sha256"], heldout_verified=True))
    for raw in args.input:
        fields = header(raw)
        sha = sha256(raw)
        if set(botnet.COLUMNS) <= fields:
            plans.append(CapturePlan(f"argus/{raw.stem}", raw, "argus", None, None, [], sha256(args.botnet_model), sha))
            continue
        if not args.general_model:
            raise ValueError("A standalone CICIDS capture requires --general-model; Argus is identified by its header")
        bundle = use_bundle(args.general_model)
        if not set([*bundle["feature_columns"], *METADATA]) <= fields:
            raise ValueError(f"Capture does not match the saved CICIDS feature schema: {raw}")
        if web_only:
            cutoff, calibration_days = None, []
        else:
            if web_policy is None:
                web_policy = read_json(args.web_policy)
            cutoff, calibration_days = default_web_threshold(web_policy), list(web_policy["reference"])
        plans.append(CapturePlan(f"cicids2017/{raw.stem}", raw, "cicids2017", bundle, cutoff,
                                 calibration_days, sha256(args.general_model), sha))
    if len({item.name for item in plans}) != len(plans) or len({item.input_sha256 for item in plans}) != len(plans):
        raise ValueError("Capture names and file contents must be distinct within a replay")
    if args.audit:
        for item in plans:
            if "Label" not in header(item.path):
                raise ValueError(f"--audit requires a Label column: {item.path}")

    journal, summaries, attack_rows = [], [], []
    for item in plans:
        capture, path, kind = item.name, item.path, item.kind
        print(f"Replaying {capture}", flush=True)
        replay = (cicids_replay(path, item.bundle, item.web_cut, args.chunksize, web_only=web_only) if kind == "cicids2017"
                  else argus_replay(path, args, folder))
        if sha256(path) != item.input_sha256:
            raise ValueError(f"Capture changed during replay: {path}")
        alerts = attach_episodes(replay.alerts, capture)
        combined = np.logical_or.reduce(list(replay.decisions.values()))
        if len(alerts) != int(combined.sum()) or alerts["row_index"].duplicated().any():
            raise RuntimeError(f"The combined detector and the alert journal disagree: {capture}")
        journal.append(alerts)
        metadata["captures"][capture] = {**replay.metadata, "input": str(path.resolve()), "format": kind,
            "input_sha256": item.input_sha256, "model_sha256": item.model_sha256,
            "scored_rows": int(replay.available.sum()), "alert_flows": len(alerts),
            "alert_episodes": int(alerts["episode"].nunique()),
            "flows_with_multiple_detectors": int(alerts[list(ALERT_FLAGS)].sum(axis=1).gt(1).sum())}
        if kind == "cicids2017":
            record = metadata["captures"][capture]
            record.update(general_train_days=item.bundle.get("train_days"),
                          general_validation_day=item.bundle.get("validation_day"), heldout_day_verified=item.heldout_verified)
            if web_only:
                record.update(web_policy_sha256=metadata["cicids_web_only_policy"]["sha256"],
                              input_used_for_web_policy_selection=item.input_sha256 in
                              web_only_document.get("selection_capture_sha256", {}).values())
            else:
                record.update(web_policy_sha256=sha256(args.web_policy), web_calibration_days=item.web_reference_days,
                              input_used_for_web_calibration=any(item.input_sha256 == web_policy["reference"][day]["sha256"]
                                                                for day in item.web_reference_days))
        if args.audit:
            rows, attacks = evaluate(capture, kind, replay, *read_labels(path, kind, len(replay.available)))
            summaries.extend(rows)
            attack_rows.extend(attacks)
            row = rows[0]
            print(f"{capture}: {row['tp']:,} TP, {row['fp']:,} FP, {row['fn']:,} FN, {row['tn']:,} TN", flush=True)
        del replay
        write_json(folder / "manifest.json", metadata)
    pd.concat(journal, ignore_index=True).to_csv(folder / "alerts.csv", index=False)
    if args.audit:
        table = pd.DataFrame(summaries)
        table.to_csv(folder / "metrics_by_capture.csv", index=False)
        group_table = pd.DataFrame(attack_rows, columns=("capture", "format", "decision", "category",
                                                        "attack", "detected", "missed", "recall"))
        group_table.to_csv(folder / "metrics_by_attack_type.csv", index=False)
        totals = []
        for (kind, variant), group in table.groupby(["format", "decision"], sort=False):
            totals.append({"format": kind, "decision": variant,
                           **metrics({key: int(group[key].sum()) for key in ("tp", "fp", "fn", "tn")}),
                           "alerts_outside_known_labels": int(group["alerts_outside_known_labels"].sum()),
                           "known_rows_unscored": int(group["known_rows_unscored"].sum())})
        pd.DataFrame(totals).to_csv(folder / "metrics_by_format.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cicids-dir", type=Path, help="Replay the five historical weekdays with their held-out models")
    parser.add_argument("--input", type=Path, action="append", default=[], help="Replay an additional flow journal")
    parser.add_argument("--general-model", type=Path, help="Saved 82-feature model for a standalone CICIDS input")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit", action="store_true", help="Read labels after replay and calculate the metrics")
    parser.add_argument("--folds", type=Path, default=Path("runs/cicids_all_days"))
    parser.add_argument("--web-policy", type=Path, default=Path("runs/cic_web_burst/frozen.json"))
    parser.add_argument("--web-only-policy", type=Path, help="Use a fixed CICIDS web rule and record ML scores in the journal")
    parser.add_argument("--botnet-model", type=Path, default=Path("runs/botnet_known_families/model.joblib"))
    parser.add_argument("--botnet-policy", type=Path, default=Path("runs/botnet_context_policy/frozen.json"))
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args(argv)
    if not (args.cicids_dir or args.input) or min(args.jobs, args.chunksize) < 1:
        parser.error("Require --cicids-dir or --input, and positive jobs and chunksize")
    folder = args.output_dir.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"status": "running", "audit": args.audit, "captures": {}, "episode_gap_seconds": EPISODE_SECONDS,
                "scope": "Offline replay; historical benchmark captures already analyzed in the project",
                "script_sha256": sha256(__file__)}
    write_json(folder / "manifest.json", metadata)
    try:
        with threadpool_limits(limits=args.jobs):
            replay_batch(args, folder, metadata)
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(folder / "manifest.json", metadata)


if __name__ == "__main__":
    main()
