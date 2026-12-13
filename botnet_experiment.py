"""Сравнить признаки потоков и скользящую историю узлов на размеченных данных CTU-13."""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from train_models import read_json, sha256, write_json

SOURCE_COLUMNS = ("StartTime", "Dur", "Proto", "SrcAddr", "DstAddr", "TotPkts",
                  "TotBytes", "SrcBytes", "Label")
FLOW_FEATURES = ("Dur", "TotPkts", "TotBytes", "SrcBytes",
                 "proto_tcp", "proto_udp", "proto_icmp", "proto_other")
HISTORY_FEATURES = ("prior_flows", "prior_distinct_destinations", "prior_same_destination",
                    "prior_mean_gap_s", "prior_gap_std_s")
VARIANTS = {"flow_only": FLOW_FEATURES, "flow_and_history": FLOW_FEATURES + HISTORY_FEATURES}
SPLITS = ("train", "valid", "test")


def rolling_history(time_us, destinations, positions, window_us):
    """Для каждого потока источника учитывать метки времени в диапазоне [t-window, t)."""
    times = time_us[positions]
    lower = np.searchsorted(time_us, times - window_us, side="left")
    upper = np.searchsorted(time_us, times, side="left")
    result = np.zeros((len(positions), len(HISTORY_FEATURES)), dtype=np.float32)
    gaps = np.diff(time_us).astype(np.float64) / 1e6
    gap_sum = np.concatenate(([0.0], np.cumsum(gaps)))
    gap_sq_sum = np.concatenate(([0.0], np.cumsum(np.square(gaps))))
    counts = Counter()
    left = right = 0
    for row, (position, lo, hi) in enumerate(zip(positions, lower, upper)):
        while right < hi:
            counts[destinations[right]] += 1
            right += 1
        while left < lo:
            key = destinations[left]
            counts[key] -= 1
            if counts[key] == 0:
                del counts[key]
            left += 1
        count = hi - lo
        result[row, :3] = (count, len(counts), counts.get(destinations[position], 0))
        if count > 1:
            mean = (gap_sum[hi - 1] - gap_sum[lo]) / (count - 1)
            mean_sq = (gap_sq_sum[hi - 1] - gap_sq_sum[lo]) / (count - 1)
            result[row, 3:] = (mean, math.sqrt(max(0.0, mean_sq - mean * mean)))
    return result


def capture_frame(path, window_seconds):
    frame = pd.read_csv(path, usecols=SOURCE_COLUMNS,
                        dtype=dict.fromkeys(("Proto", "SrcAddr", "DstAddr", "Label"), "category"))
    source_rows = len(frame)
    labels = frame["Label"].astype("string").fillna("").str.strip().str.lower()
    labels = labels.str.removeprefix("flow=")
    botnet = labels.str.match(r"^from-botnet(?:-|$)").to_numpy(dtype=bool)
    normal = labels.str.match(r"^from-normal(?:-|$)").to_numpy(dtype=bool)
    frame["target"] = np.select([botnet, normal], [1, 0], default=-1).astype(np.int8)

    timestamps = pd.to_datetime(frame["StartTime"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    numeric = ["Dur", "TotPkts", "TotBytes", "SrcBytes"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    values = frame[numeric].to_numpy(dtype=np.float64)
    usable = (timestamps.notna().to_numpy() & np.isfinite(values).all(axis=1)
              & (values >= 0).all(axis=1) & (values <= np.finfo(np.float32).max).all(axis=1)
              & frame["SrcAddr"].notna().to_numpy() & frame["DstAddr"].notna().to_numpy())
    end = timestamps.loc[usable] + pd.to_timedelta(frame.loc[usable, "Dur"], unit="s", errors="coerce")
    # Отбрасываем строки, для которых не удалось вычислить допустимое время окончания потока.
    end = end.dropna()
    frame = frame.loc[end.index].copy()
    frame["completed_us"] = end.to_numpy(dtype="datetime64[us]").view(np.int64)
    scored = frame.loc[frame["target"] >= 0].copy()
    sources = set(scored["SrcAddr"].astype(str))
    if scored["target"].nunique() != 2:
        raise ValueError(f"{path.name} requires From-Botnet and From-Normal rows")
    protocol = scored["Proto"].astype("string").fillna("").str.lower()
    for name in ("tcp", "udp", "icmp"):
        scored[f"proto_{name}"] = protocol.eq(name).astype(np.float32)
    scored["proto_other"] = (~protocol.isin(("tcp", "udp", "icmp"))).astype(np.float32)
    history = pd.DataFrame(0.0, index=scored.index, columns=HISTORY_FEATURES, dtype=np.float32)
    # Весь обмен с известным источником может пополнять историю без учёта меток.
    # В оценку качества входят только строки From-* с известным целевым классом.
    relevant = frame.loc[frame["SrcAddr"].isin(sources),
                         ["SrcAddr", "DstAddr", "completed_us", "target"]]
    relevant = relevant.sort_values("completed_us", kind="stable")
    for _, group in relevant.groupby("SrcAddr", observed=True, sort=False):
        positions = np.flatnonzero(group["target"].to_numpy() >= 0)
        codes, _ = pd.factorize(group["DstAddr"], sort=False)
        features = rolling_history(group["completed_us"].to_numpy(), codes,
                                   positions, int(window_seconds * 1e6))
        history.loc[group.index[positions], :] = features
    feature_columns = list(FLOW_FEATURES)
    result = pd.concat([scored[feature_columns].astype(np.float32), history,
                        scored[["target"]]], axis=1, ignore_index=False).reset_index(drop=True)
    normal_count = int((result["target"] == 0).sum())
    botnet_count = len(result) - normal_count
    return result, sources, {
        "source_rows": source_rows, "valid_history_rows": len(frame),
        "normal": normal_count, "botnet": botnet_count,
        "distinct_scored_source_addresses": len(sources),
        "excluded_from_scoring_rows": source_rows - len(result),
        "invalid_history_rows": source_rows - len(frame),
    }


def threshold_for_fpr(y, scores, target_fpr):
    negative = np.sort(scores[y == 0])[::-1]
    allowed = math.floor(len(negative) * target_fpr)
    # Одинаковые оценки на границе исключаем целой группой.
    # Среди порогов, укладывающихся в лимит проверки, выбираем дающий больше обнаружений.
    threshold = np.nextafter(negative[allowed], np.inf)
    return float(threshold), allowed


def metric_row(variant, split, label, y, scores, threshold):
    from sklearn.metrics import average_precision_score

    prediction = scores >= threshold
    botnet = y == 1
    tp = int((prediction & botnet).sum())
    fp = int((prediction & ~botnet).sum())
    positives = int(botnet.sum())
    negatives = len(y) - positives
    return {"variant": variant, "split": split, "capture": label, "threshold": threshold,
            "normal": negatives, "botnet": positives, "detected": tp,
            "missed": positives - tp, "false_alerts": fp, "true_negatives": negatives - fp,
            "recall": tp / positives, "false_positive_rate": fp / negatives,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "f1": 2 * tp / (positives + tp + fp),
            "average_precision": float(average_precision_score(y, scores))}


def validate_sources(sources):
    captures = {entry["capture"] for entry in sources}
    if len(captures) != len(sources) or any(not c.isdecimal() for c in captures):
        raise ValueError("Every capture must have a unique numeric ID")
    families = {split: {s["family"].casefold() for s in sources if s["split"] == split}
                for split in SPLITS}
    if set(s["split"] for s in sources) != set(SPLITS):
        raise ValueError("The manifest must contain train, valid and test captures")
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if families[left] & families[right]:
            raise ValueError(f"Botnet families overlap between {left} and {right}")


def run(args):
    from importlib.metadata import version

    import joblib
    from lightgbm import LGBMClassifier
    from threadpoolctl import threadpool_limits

    sources = read_json(args.sources)
    validate_sources(sources)
    paths = {spec["capture"]: args.input_dir / f"ctu13_{spec['capture']}.binetflow" for spec in sources}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing flow files: " + ", ".join(missing))
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise ValueError(f"Use an empty output directory: {run_dir}")
    (run_dir / "models").mkdir()
    config = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
              "min_child_samples": 30, "reg_lambda": 1.0, "class_weight": "balanced",
              "n_jobs": args.jobs, "random_state": 42, "deterministic": True,
              "force_col_wise": True, "verbosity": -1}
    audit = {"status": "running", "target_fpr": args.max_fpr, "window_seconds": args.window_seconds,
             "model_parameters": config, "sources": sources, "captures": {},
             "features": VARIANTS, "python": sys.version,
             "script_sha256": sha256(__file__),
             "versions": {p: version(p) for p in ("numpy", "pandas", "lightgbm", "scikit-learn", "joblib")}}
    seen_sources = {split: set() for split in SPLITS}

    def prepare(split):
        for spec in sources:
            if spec["split"] != split:
                continue
            capture = spec["capture"]
            start = perf_counter()
            frame, addresses, counts = capture_frame(paths[capture], args.window_seconds)
            audit["captures"][capture] = {**counts, "prepare_seconds": perf_counter() - start,
                                            "sha256": sha256(paths[capture])}
            seen_sources[split].update(addresses)
            print(f"{split} {capture} ({spec['family']}): {counts['normal']} normal; "
                  f"{counts['botnet']} botnet", flush=True)
            yield capture, frame

    write_json(run_dir / "manifest.json", audit)
    rows = []
    thresholds = {}
    try:
        with threadpool_limits(limits=args.jobs):
            train = pd.concat([df for _, df in prepare("train")], ignore_index=True)
            valid = pd.concat([df for _, df in prepare("valid")], ignore_index=True)
            y_train, y_valid = train["target"].to_numpy(), valid["target"].to_numpy()
            for name, features in VARIANTS.items():
                columns = list(features)
                model = LGBMClassifier(**config)
                start = perf_counter()
                model.fit(train[columns], y_train)
                elapsed = perf_counter() - start
                scores = model.predict_proba(valid[columns])[:, 1]
                threshold, allowed = threshold_for_fpr(y_valid, scores, args.max_fpr)
                row = metric_row(name, "valid", "all", y_valid, scores, threshold)
                if row["false_alerts"] > allowed:
                    raise RuntimeError("Selected threshold exceeds validation false-alert budget")
                rows.append(row)
                model_path = run_dir / "models" / f"{name}.joblib"
                joblib.dump({"model": model, "features": columns, "threshold": threshold,
                             "window_seconds": args.window_seconds}, model_path, compress=3)
                thresholds[name] = {"threshold": threshold, "allowed_valid_false_alerts": allowed,
                                    "fit_seconds": elapsed, "model_sha256": sha256(model_path)}
            write_json(run_dir / "thresholds.json", thresholds)
            audit["thresholds_sha256"] = sha256(run_dir / "thresholds.json")
            print("Models and thresholds saved. Opening test captures.", flush=True)
            test = list(prepare("test"))
            for name, features in VARIANTS.items():
                model_path = run_dir / "models" / f"{name}.joblib"
                if sha256(model_path) != thresholds[name]["model_sha256"]:
                    raise ValueError(f"Model changed after validation: {name}")
                bundle = joblib.load(model_path)
                groups_y, groups_scores = [], []
                for capture, frame in test:
                    y = frame["target"].to_numpy()
                    scores = bundle["model"].predict_proba(frame[list(features)])[:, 1]
                    rows.append(metric_row(name, "test", capture, y, scores, bundle["threshold"]))
                    groups_y.append(y)
                    groups_scores.append(scores)
                rows.append(metric_row(name, "test", "all", np.concatenate(groups_y),
                                       np.concatenate(groups_scores), bundle["threshold"]))
            audit["shared_scored_source_addresses"] = {
                f"{left}_{right}": len(seen_sources[left] & seen_sources[right])
                for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
            }
        result = pd.DataFrame(rows)
        result.to_csv(run_dir / "results.csv", index=False)
        print(result[["variant", "split", "capture", "detected", "botnet", "recall",
                      "false_alerts", "normal", "false_positive_rate", "average_precision"]]
              .to_string(index=False), flush=True)
        audit["status"] = "completed"
    except BaseException as exc:
        audit.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(run_dir / "manifest.json", audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data_ctu13"))
    parser.add_argument("--sources", type=Path, default=Path("botnet_ctu13_sources.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/botnet_ctu13"))
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--max-fpr", type=float, default=0.001)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.window_seconds <= 0 or args.jobs <= 0 or not 0 <= args.max_fpr < 1:
        parser.error("Window and jobs must be positive, and max-fpr must be in [0, 1)")
    run(args)


if __name__ == "__main__":
    main()
