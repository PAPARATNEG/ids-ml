"""Настроить детектор ботнетов по целым семействам CTU-13 и один раз запустить тест."""

from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest
from threadpoolctl import threadpool_limits

from botnet_experiment import (FLOW_FEATURES, HISTORY_FEATURES, SOURCE_COLUMNS,
                               metric_row, rolling_history, threshold_for_fpr)
from train_models import read_json, sha256, write_json

WINDOWS = (10, 60, 600)
EXTRA_FLOW = ("source_byte_fraction", "mean_packet_bytes", "packet_rate", "byte_rate",
              "dst_port_low", "dst_port_dynamic", "dst_port_dns", "dst_port_web",
              "dst_port_mail", "two_way", "completed_state", "reset_state")
WINDOW_FEATURES = tuple(f"w{window}_{name}" for window in WINDOWS for name in HISTORY_FEATURES)
FEATURES = FLOW_FEATURES + EXTRA_FLOW + WINDOW_FEATURES
PROFILES = {
    "flow_baseline": ("gbm", FLOW_FEATURES),
    "flow_extended": ("gbm", FLOW_FEATURES + EXTRA_FLOW),
    "history_60s": ("gbm", FLOW_FEATURES + EXTRA_FLOW + tuple(
        name for name in WINDOW_FEATURES if name.startswith("w60_"))),
    "history_multiscale": ("gbm", FEATURES),
    "history_shallow": ("shallow_gbm", FEATURES),
    "history_extra_trees": ("extra_trees", FEATURES),
    "history_novelty": ("novelty", FEATURES),
    "history_recent_evidence": ("gbm", FEATURES),
    "history_sustained_evidence": ("gbm", FEATURES),
}
EVIDENCE = {"history_recent_evidence": (60, 1.0),
            "history_sustained_evidence": (300, 0.65)}
FINAL_CALIBRATION = ("Murlo", "NSIS.ay")


def load_plan(path):
    plan = read_json(path)
    ids = [row["capture"] for row in plan]
    if len(set(ids)) != len(ids) or not all(i.isascii() and i.isdecimal() for i in ids):
        raise ValueError("Every capture needs a unique numeric ID")
    split = {name: [row for row in plan if row["split"] == name] for name in ("development", "holdout")}
    if sum(map(len, split.values())) != len(plan) or not all(split.values()):
        raise ValueError("The plan must contain development and holdout captures")
    families = {name: {row["family"].casefold() for row in rows} for name, rows in split.items()}
    if families["development"] & families["holdout"]:
        raise ValueError("A holdout family also appears in development")
    return split


def feature_frame(path):
    numeric = ("Dur", "TotPkts", "TotBytes", "SrcBytes")
    category = ("Proto", "SrcAddr", "DstAddr", "Label", "State", "Dir")
    frame = pd.read_csv(path, usecols=(*SOURCE_COLUMNS, "Dport", "Dir", "State"),
                        dtype={**dict.fromkeys(category, "category"), "Dport": "string"})
    total = len(frame)
    labels = frame["Label"].astype("string").fillna("").str.strip().str.lower().str.removeprefix("flow=")
    frame["target"] = np.select([labels.str.match(r"^from-botnet(?:-|$)"),
                                 labels.str.match(r"^from-normal(?:-|$)")], [1, 0], default=-1).astype("int8")
    timestamps = pd.to_datetime(frame["StartTime"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    frame[list(numeric)] = frame[list(numeric)].apply(pd.to_numeric, errors="coerce")
    values = frame[list(numeric)].to_numpy(dtype=np.float64)
    usable = (timestamps.notna().to_numpy() & np.isfinite(values).all(axis=1)
              & (values >= 0).all(axis=1) & (values <= 1e15).all(axis=1)
              & frame["SrcAddr"].notna().to_numpy() & frame["DstAddr"].notna().to_numpy())
    end = (timestamps.loc[usable] + pd.to_timedelta(frame.loc[usable, "Dur"], unit="s",
                                                   errors="coerce")).dropna()
    frame = frame.loc[end.index].copy()
    frame["completed_us"] = end.to_numpy(dtype="datetime64[us]").view(np.int64)
    labelled = frame.loc[frame["target"] >= 0]
    if labelled["target"].nunique() != 2:
        raise ValueError(f"{path.name} requires From-Botnet and From-Normal rows")
    sources = set(labelled["SrcAddr"].astype(str))
    # Оцениваем остальной трафик этих источников, чтобы история и оценки модели
    # не зависели от наличия меток у входных потоков.
    scored = frame.loc[frame["SrcAddr"].isin(sources)]
    out = scored[list(numeric)].copy()
    protocol = scored["Proto"].astype("string").fillna("").str.lower()
    for name in ("tcp", "udp", "icmp"):
        out[f"proto_{name}"] = protocol.eq(name)
    out["proto_other"] = ~protocol.isin(("tcp", "udp", "icmp"))
    out["source_byte_fraction"] = np.clip(out["SrcBytes"] / np.maximum(1, out["TotBytes"]), 0, 1)
    out["mean_packet_bytes"] = out["TotBytes"] / np.maximum(1, out["TotPkts"])
    out["packet_rate"] = out["TotPkts"] / np.maximum(0.001, out["Dur"])
    out["byte_rate"] = out["TotBytes"] / np.maximum(0.001, out["Dur"])
    port = pd.to_numeric(scored["Dport"], errors="coerce").fillna(-1)
    transport = protocol.isin(("tcp", "udp"))
    out["dst_port_low"] = transport & port.between(0, 1023)
    out["dst_port_dynamic"] = transport & port.between(49152, 65535)
    out["dst_port_dns"] = transport & port.eq(53)
    out["dst_port_web"] = transport & port.isin((80, 443))
    out["dst_port_mail"] = transport & port.isin((25, 110, 143, 465, 587, 993, 995))
    out["two_way"] = scored["Dir"].astype("string").fillna("").str.strip().eq("<->")
    state = scored["State"].astype("string").fillna("").str.strip().str.upper()
    out["completed_state"] = state.isin(("CON", "FIN"))
    out["reset_state"] = state.str.contains("RST", regex=False)

    history = pd.DataFrame(0.0, index=scored.index, columns=WINDOW_FEATURES, dtype="float32")
    relevant = scored[["SrcAddr", "DstAddr", "completed_us"]]
    relevant = relevant.sort_values("completed_us", kind="stable")
    for _, group in relevant.groupby("SrcAddr", observed=True, sort=False):
        positions = np.arange(len(group))
        codes, _ = pd.factorize(group["DstAddr"], sort=False)
        completion = group["completed_us"].to_numpy()
        windows = [rolling_history(completion, codes, positions, window * 1_000_000) for window in WINDOWS]
        history.loc[group.index[positions], :] = np.column_stack(windows)
    output = pd.concat([out.astype("float32"), history, scored[["target"]]], axis=1).reset_index(drop=True)
    output["_completed_us"] = scored["completed_us"].to_numpy()
    output["_source_code"] = pd.factorize(scored["SrcAddr"], sort=False)[0]
    return output, {
        "source_rows": total, "history_rows": len(frame), "flows_scored_for_context": len(output),
        "normal": int(output["target"].eq(0).sum()), "botnet": int(output["target"].eq(1).sum()),
        "sha256": sha256(path), "scored_source_count": len(sources),
    }


def prepare(rows, input_dir):
    matrices, counts = {}, {}
    for row in rows:
        capture = row["capture"]
        start = perf_counter()
        matrices[capture], counts[capture] = feature_frame(input_dir / f"ctu13_{capture}.binetflow")
        seconds = perf_counter() - start
        print(f"Capture {capture} ({row['family']}): {counts[capture]['normal']} normal, "
              f"{counts[capture]['botnet']} Botnet, {seconds:.1f} s", flush=True)
    return matrices, counts


def by_family(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["family"], []).append(row["capture"])
    return groups


def fit(profile, train_ids, frames, jobs):
    algorithm, features = PROFILES[profile]
    columns = list(features)
    training = pd.concat([frames[cap] for cap in train_ids], keys=train_ids, names=["capture", "row"])
    training = training.loc[training["target"] >= 0]
    target = training["target"]
    # Каждый захват вносит одинаковый суммарный вес в пределах класса.
    # Большие записи и семейства с большим объёмом трафика не получают чрезмерного веса.
    frequency = training.groupby(["capture", "target"])["target"].transform("size")
    weight = (len(training) / (2 * len(train_ids) * frequency)).to_numpy()
    if algorithm == "novelty":
        model = IsolationForest(n_estimators=140, max_samples=512, n_jobs=jobs, random_state=42)
        model.fit(training.loc[target.eq(0), columns])
    elif algorithm == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=6, max_features=0.65,
                                     n_jobs=jobs, random_state=42)
        model.fit(training[columns], target, sample_weight=weight)
    else:
        shallow = algorithm == "shallow_gbm"
        model = LGBMClassifier(n_estimators=160 if shallow else 240, learning_rate=0.045,
                               num_leaves=7 if shallow else 23, min_child_samples=80 if shallow else 35,
                               reg_lambda=6 if shallow else 2, n_jobs=jobs, random_state=42,
                               deterministic=True, force_col_wise=True, verbosity=-1)
        model.fit(training[columns], target, sample_weight=weight)
    return {"profile": profile, "features": columns, "algorithm": algorithm, "model": model}


def earlier_peak(times, scores, window_us):
    """Предыдущий максимум по источнику в [t-window, t) без потоков с той же отметкой времени."""
    result = np.zeros_like(scores)
    candidates = deque()
    eligible = 0
    for index, timestamp in enumerate(times):
        while eligible < index and times[eligible] < timestamp:
            while candidates and scores[candidates[-1]] <= scores[eligible]:
                candidates.pop()
            candidates.append(eligible)
            eligible += 1
        while candidates and times[candidates[0]] < timestamp - window_us:
            candidates.popleft()
        if candidates:
            result[index] = scores[candidates[0]]
    return result


def score(bundle, frame):
    x = frame[bundle["features"]]
    if bundle["algorithm"] == "novelty":
        return -bundle["model"].score_samples(x)
    raw = bundle["model"].predict_proba(x)[:, 1]
    if bundle["profile"] not in EVIDENCE:
        return raw
    window, strength = EVIDENCE[bundle["profile"]]
    result = raw.copy()
    for _, group in frame.groupby("_source_code", sort=False):
        ordered = group.sort_values("_completed_us", kind="stable")
        index = ordered.index.to_numpy()
        previous = earlier_peak(ordered["_completed_us"].to_numpy(), raw[index], window * 1_000_000)
        result[index] += strength * np.maximum(0, previous - raw[index])
    return result


def calibrate(bundle, ids, frames, budget):
    thresholds = {}
    for cap in ids:
        frame = frames[cap]
        y = frame["target"].to_numpy()
        known = y >= 0
        threshold, allowed = threshold_for_fpr(y[known], score(bundle, frame)[known], budget)
        thresholds[cap] = {"threshold": threshold, "false_alerts_allowed": allowed}
    return max(row["threshold"] for row in thresholds.values()), thresholds


def observations(bundle, ids, frames, rows, split, threshold):
    result = []
    for cap in ids:
        frame = frames[cap]
        y = frame["target"].to_numpy()
        known = y >= 0
        row = metric_row(bundle["profile"], split, cap, y[known], score(bundle, frame)[known], threshold)
        result.append({**row, "family": rows[cap]["family"]})
    return result


def rank_profiles(results, budget, min_recall):
    aggregate = []
    for name, rows in results.groupby("variant", sort=False):
        ok_fpr = rows["false_positive_rate"].le(budget)
        compliant_recall = rows["recall"].where(ok_fpr, 0)
        passed = ok_fpr & rows["recall"].ge(min_recall)
        aggregate.append({"variant": name,
                          "families_passing": int(passed.groupby(rows["family"]).all().sum()),
                          "captures_passing": int(passed.sum()),
                          "captures_within_fpr": int(ok_fpr.sum()),
                          "mean_family_recall_within_budget": float(compliant_recall.groupby(rows["family"]).mean().mean()),
                          "mean_family_ap": float(rows.groupby("family")["average_precision"].mean().mean())})
    return pd.DataFrame(aggregate).sort_values(
        ["families_passing", "captures_passing", "mean_family_recall_within_budget",
         "captures_within_fpr", "mean_family_ap"], ascending=False, kind="stable")


def develop(args, plan, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise ValueError(f"Use an empty output directory: {run_dir}")
    records = {row["capture"]: row for row in plan["development"]}
    families = by_family(plan["development"])
    keys = sorted(families)
    if len(keys) < 4 or not set(FINAL_CALIBRATION).issubset(keys):
        raise ValueError("Need four or more development families, including both calibration families")
    frames, counts = prepare(plan["development"], args.input_dir)
    dev_results = []
    for index, held in enumerate(keys):
        calibrators = [keys[(index + offset) % len(keys)] for offset in (1, 2)]
        fit_ids = [cap for family, ids in families.items() if family not in [held, *calibrators] for cap in ids]
        cal_ids = [cap for family in calibrators for cap in families[family]]
        for profile in PROFILES:
            bundle = fit(profile, fit_ids, frames, args.jobs)
            threshold, _ = calibrate(bundle, cal_ids, frames, args.max_fpr)
            dev_results.extend(observations(bundle, families[held], frames, records, "dev", threshold))
        print(f"Development fold complete: {held}", flush=True)
    table = pd.DataFrame(dev_results)
    table.to_csv(run_dir / "development.csv", index=False)
    ranking = rank_profiles(table, args.max_fpr, args.min_recall)
    ranking.to_csv(run_dir / "candidate_ranking.csv", index=False)
    print(ranking.to_string(index=False), flush=True)
    winner = ranking.iloc[0]["variant"]
    cal_ids = [cap for family in FINAL_CALIBRATION for cap in families[family]]
    fit_ids = [cap for cap in records if cap not in cal_ids]
    bundle = fit(winner, fit_ids, frames, args.jobs)
    threshold, cal = calibrate(bundle, cal_ids, frames, args.max_fpr)
    bundle["threshold"] = threshold
    joblib.dump(bundle, run_dir / "model.joblib", compress=3)
    pd.DataFrame(observations(bundle, cal_ids, frames, records, "calibration", threshold)).to_csv(
        run_dir / "calibration.csv", index=False)
    write_json(run_dir / "frozen.json", {"profile": winner, "threshold": threshold,
        "target_fpr": args.max_fpr, "min_recall": args.min_recall, "model_sha256": sha256(run_dir / "model.joblib"),
        "code_sha256": sha256(__file__), "plan_sha256": sha256(args.sources),
        "development": counts, "train_captures": fit_ids, "calibration": cal,
        "holdout": plan["holdout"], "earlier_evidence": EVIDENCE.get(winner)})
    print(f"Frozen: {winner}. Holdout records remain unopened.", flush=True)


def evaluate(args, plan, run_dir):
    freeze = read_json(run_dir / "frozen.json")
    if (run_dir / "holdout.csv").exists():
        raise FileExistsError("This candidate already has holdout results")
    if (freeze["model_sha256"] != sha256(run_dir / "model.joblib")
            or freeze["code_sha256"] != sha256(__file__) or freeze["plan_sha256"] != sha256(args.sources)):
        raise ValueError("The frozen model, evaluation code or data plan changed")
    bundle = joblib.load(run_dir / "model.joblib")
    frames, counts = prepare(plan["holdout"], args.input_dir)
    records = {row["capture"]: row for row in plan["holdout"]}
    table = pd.DataFrame(observations(bundle, records, frames, records, "holdout", freeze["threshold"]))
    table["acceptance_passed"] = (table["recall"].ge(freeze["min_recall"])
                                  & table["false_positive_rate"].le(freeze["target_fpr"]))
    table.to_csv(run_dir / "holdout.csv", index=False)
    write_json(run_dir / "holdout_manifest.json", {"passed": bool(table["acceptance_passed"].all()),
        "frozen_sha256": sha256(run_dir / "frozen.json"), "captures": counts})
    print(table[["capture", "family", "detected", "botnet", "recall", "false_alerts", "normal",
                 "false_positive_rate", "average_precision", "acceptance_passed"]].to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "evaluate"))
    parser.add_argument("--input-dir", type=Path, default=Path("data_ctu13"))
    parser.add_argument("--sources", type=Path, default=Path("botnet_robust_sources.json"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/botnet_cross_family"))
    parser.add_argument("--max-fpr", type=float, default=0.001)
    parser.add_argument("--min-recall", type=float, default=0.5)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if not 0 <= args.max_fpr < 1 or not 0 <= args.min_recall <= 1 or args.jobs < 1:
        parser.error("Require 0 <= max-fpr < 1, 0 <= min-recall <= 1 and positive jobs")
    with threadpool_limits(limits=args.jobs):
        action = develop if args.stage == "develop" else evaluate
        action(args, load_plan(args.sources), args.run_dir)


if __name__ == "__main__":
    main()
