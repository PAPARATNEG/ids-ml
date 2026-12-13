"""Настроить накопление оценок по прошлым потокам и выполнить проверку на CTU-13 03."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import botnet_robust as robust
from botnet_experiment import metric_row, threshold_for_fpr
from train_models import read_json, sha256, write_json

CALIBRATION = ("08", "12")
DEVELOPMENT = ("01", "10")
HOLDOUT = "03"
HOLDOUT_URL = ("https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-44/"
               "detailed-bidirectional-flow-labels/capture20110812.binetflow")
PROTOCOLS = ("tcp", "udp", "icmp", "other")
FPR = 0.001
RECALL = 0.5


def load_capture(args, capture, model):
    frame, counts = robust.feature_frame(args.input_dir / f"ctu13_{capture}.binetflow")
    values = robust.score(model, frame)
    protocol = frame[[f"proto_{name}" for name in PROTOCOLS]].to_numpy().argmax(axis=1)
    print(f"Capture {capture}: {counts['normal']} normal; {counts['botnet']} Botnet", flush=True)
    return frame, values, protocol, counts


def peak_by_source(frame, raw, seconds):
    previous = np.zeros_like(raw)
    previous_tcp = np.zeros_like(raw)
    for _, group in frame.groupby("_source_code", sort=False):
        order = group.sort_values("_completed_us", kind="stable")
        index = order.index.to_numpy()
        times = order["_completed_us"].to_numpy()
        tcp = order["proto_tcp"].eq(1).to_numpy()
        previous[index] = robust.earlier_peak(times, raw[index], seconds * 1_000_000)
        previous_tcp[index] = robust.earlier_peak(times, np.where(tcp, raw[index], 0), seconds * 1_000_000)
    return previous, previous_tcp


def contextual_scores(kind, raw, frame, previous, previous_tcp):
    if kind == "all":
        return np.maximum(raw, previous)
    if kind == "blend":
        return np.maximum(raw, 0.8 * previous + 0.2 * raw)
    if kind == "tcp_udp":
        return np.where(frame["proto_udp"].eq(1), np.maximum(raw, previous_tcp), raw)
    if kind == "raw":
        return raw
    raise ValueError(f"Unknown context policy: {kind}")


def thresholds_for(captures, values, mode):
    thresholds = []
    for code in (range(4) if mode == "per_protocol" else [None]):
        cuts = []
        for capture in CALIBRATION:
            target, protocol = captures[capture]
            select = target >= 0
            if code is not None:
                select &= protocol == code
            if (target[select] == 0).any():
                threshold, _ = threshold_for_fpr(target[select], values[capture][select], FPR)
                cuts.append(threshold)
        thresholds.append(max(cuts, default=2.0))
    return thresholds if mode == "per_protocol" else thresholds * 4


def measures(kind, seconds, mode, capture, target, protocols, scores, thresholds, split):
    known = target >= 0
    cut = np.asarray(thresholds)[protocols[known]]
    result = metric_row(kind, split, capture, target[known], scores[known] - cut, 0.0)
    del result["threshold"]
    # Вычитаем порог протокола из оценки, чтобы получить общую границу решения.
    # AP в этой строке считается по расстоянию оценки до порога.
    result.update(window_seconds=seconds, mode=mode,
                  acceptance_passed=bool(result["recall"] >= RECALL and result["false_positive_rate"] <= FPR))
    return result


def develop(args, model):
    directory = args.run_dir
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {directory}")
    data = {cap: load_capture(args, cap, model) for cap in (*CALIBRATION, *DEVELOPMENT)}
    targets = {cap: (frame["target"].to_numpy(), protocol) for cap, (frame, _, protocol, _) in data.items()}
    results = []
    candidates = []
    for seconds in (0, 30, 60, 180, 600, 1800):
        peaks = {cap: peak_by_source(frame, raw, seconds) for cap, (frame, raw, _, _) in data.items()} if seconds else {}
        for kind in (("raw",) if seconds == 0 else ("all", "blend", "tcp_udp")):
            values = {cap: contextual_scores(kind, raw, frame, *peaks.get(cap, (None, None)))
                      for cap, (frame, raw, _, _) in data.items()}
            for mode in ("global", "per_protocol"):
                thresholds = thresholds_for(targets, values, mode)
                rows = [measures(kind, seconds, mode, cap, *targets[cap], values[cap], thresholds, split)
                        for split, sets in (("calibration", CALIBRATION), ("dev", DEVELOPMENT)) for cap in sets]
                if any(row["false_positive_rate"] > FPR for row in rows if row["split"] == "calibration"):
                    raise RuntimeError("The selected threshold violates calibration budget")
                dev = [row for row in rows if row["split"] == "dev"]
                passing = sum(row["acceptance_passed"] for row in dev)
                compliant_recall = sum(row["recall"] for row in dev if row["false_positive_rate"] <= FPR) / len(dev)
                candidates.append({"kind": kind, "window_seconds": seconds, "mode": mode, "thresholds": thresholds,
                                   "dev_captures_passing": passing, "dev_mean_recall_within_budget": compliant_recall})
                results.extend(rows)
    ranking = sorted(candidates, key=lambda row: (-row["dev_captures_passing"], -row["dev_mean_recall_within_budget"],
                                                    row["mode"] != "global", row["window_seconds"]))
    policy = ranking[0]
    pd.DataFrame(results).to_csv(directory / "development.csv", index=False)
    write_json(directory / "candidate_ranking.json", ranking)
    write_json(directory / "frozen.json", {**policy, "model_sha256": sha256(args.model),
        "policy_code_sha256": sha256(__file__), "features_code_sha256": sha256(robust.__file__),
        "target_fpr": FPR, "min_recall": RECALL, "holdout": HOLDOUT, "holdout_url": HOLDOUT_URL,
        "input_counts": {cap: detail[-1] for cap, detail in data.items()}})
    print("Selected policy", policy, "Capture 03 remains unopened.", flush=True)


def evaluate(args, model):
    directory = args.run_dir
    policy = read_json(directory / "frozen.json")
    if (directory / "holdout.csv").exists():
        raise FileExistsError("This policy already has holdout results")
    if (policy["model_sha256"] != sha256(args.model) or policy["features_code_sha256"] != sha256(robust.__file__)
            or policy["policy_code_sha256"] != sha256(__file__) or policy["holdout"] != HOLDOUT):
        raise ValueError("The frozen policy files changed")
    frame, raw, protocol, counts = load_capture(args, HOLDOUT, model)
    seconds = policy["window_seconds"]
    peaks = peak_by_source(frame, raw, seconds) if seconds else (None, None)
    score = contextual_scores(policy["kind"], raw, frame, *peaks)
    target = frame["target"].to_numpy()
    row = measures(policy["kind"], seconds, policy["mode"], HOLDOUT, target, protocol, score,
                   policy["thresholds"], "holdout")
    pd.DataFrame([row]).to_csv(directory / "holdout.csv", index=False)
    write_json(directory / "holdout_manifest.json", {"passed": row["acceptance_passed"],
        "frozen_sha256": sha256(directory / "frozen.json"), "capture": counts})
    print(row, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "evaluate"))
    parser.add_argument("--input-dir", type=Path, default=Path("data_ctu13"))
    parser.add_argument("--model", type=Path, default=Path("runs/botnet_known_families/model.joblib"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/botnet_context_policy"))
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("Require positive jobs")
    source = read_json(args.model.with_name("frozen.json"))
    if source["model_sha256"] != sha256(args.model) or source["features_code_sha256"] != sha256(robust.__file__):
        raise ValueError("The source model or features changed")
    if set(source["train_captures"]) & set((*CALIBRATION, *DEVELOPMENT, HOLDOUT)):
        raise ValueError("Policy calibration, validation, and holdout must be outside model training")
    model = joblib.load(args.model)
    with threadpool_limits(limits=args.jobs):
        action = develop if args.stage == "develop" else evaluate
        action(args, model)


if __name__ == "__main__":
    main()
