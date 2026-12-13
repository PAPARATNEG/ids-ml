"""Настроить тревоги о всплесках по отправителю, получателю и их паре на обычных потоках CIC."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from botnet_experiment import threshold_for_fpr
from cic_cross_dataset import normalize_label
from cic_traffic_history import earlier_counts
from cicids_all_days import counts, rates
from train_models import sha256, write_json

COLUMNS = ("Timestamp", "Flow Duration", "Protocol", "Src IP", "Dst IP", "Dst Port",
           "Flow Bytes/s", "Flow Packets/s", "Label")
WINDOWS = (5, 30)
GROUPS = ("sender_service", "receiver_service", "sender_receiver_service")
RULES = tuple(f"{group}_{window}s" for group in GROUPS for window in WINDOWS)
CALIBRATION = {"mon_tue": ("monday", "tuesday"), "all_reference_days": ("monday", "tuesday", "thursday")}
TEST = {"wednesday": "hulk", "friday": "ddos"}


@dataclass
class Observed:
    values: np.ndarray
    y: np.ndarray
    meta: dict


def build_capture(path, attack, chunksize):
    dates, classes = [], []
    groups = {name: [] for name in GROUPS}
    audit = Counter()
    for frame in pd.read_csv(path, usecols=COLUMNS,
                             dtype={key: "string" for key in ("Label", "Timestamp", "Src IP", "Dst IP")},
                             chunksize=chunksize, low_memory=False):
        audit["rows"] += len(frame)
        timestamp = pd.to_datetime(frame["Timestamp"], format="mixed", errors="coerce")
        duration = pd.to_numeric(frame["Flow Duration"], errors="coerce").to_numpy(dtype=np.float64)
        protocol = pd.to_numeric(frame["Protocol"], errors="coerce").to_numpy(dtype=np.float64)
        port = pd.to_numeric(frame["Dst Port"], errors="coerce").to_numpy(dtype=np.float64)
        src, dst = frame["Src IP"].str.strip(), frame["Dst IP"].str.strip()
        current_rates = frame[["Flow Bytes/s", "Flow Packets/s"]].apply(pd.to_numeric, errors="coerce").to_numpy(
            dtype=np.float64)
        valid = (timestamp.notna().to_numpy() & np.isfinite(duration) & (duration >= 0) & (duration <= 1e15)
                 & np.isfinite(protocol) & (protocol >= 0) & (protocol <= 255) & (protocol == np.floor(protocol))
                 & np.isfinite(port) & (port >= 0) & (port <= 65535) & (port == np.floor(port))
                 & src.fillna("").ne("").to_numpy() & dst.fillna("").ne("").to_numpy()
                 & np.isfinite(current_rates).all(axis=1))
        if not valid.any():
            continue
        start = timestamp.to_numpy(dtype="datetime64[us]").view(np.int64)[valid]
        dates.append((start + np.rint(duration[valid]).astype(np.int64)) // 1_000_000)
        label = normalize_label(frame.loc[valid, "Label"])
        target = (label == attack) & (attack != "normal")
        classes.append(np.select((target, label == "normal"), (1, 0), default=-1).astype(np.int8))
        keys = pd.DataFrame({"src": src.loc[valid], "dst": dst.loc[valid],
                             "service": protocol[valid].astype(np.int64) * 65536 + port[valid].astype(np.int64)})
        for name, features in zip(GROUPS, (("src", "service"), ("dst", "service"), ("src", "dst", "service"))):
            groups[name].append(pd.util.hash_pandas_object(keys[list(features)], index=False).to_numpy(dtype=np.uint64))
        audit["valid_context_rows"] += int(valid.sum())
    seconds, all_labels = np.concatenate(dates), np.concatenate(classes)
    positions = np.flatnonzero(all_labels >= 0)
    y = all_labels[positions]
    values = np.column_stack([earlier_counts(seconds, np.concatenate(groups[key]), positions, WINDOWS) for key in GROUPS])
    return Observed(values, y, {**dict(audit), "sha256": sha256(path), "normal": int((y == 0).sum()),
                                "attack": int((y == 1).sum())})


def calibrate(captures, names, budget, *, joint):
    budget_per_rule = budget / len(RULES) if joint else budget
    cuts = []
    for index in range(len(RULES)):
        cuts.append(max(threshold_for_fpr(captures[day].y, captures[day].values[:, index].astype(np.float64),
                                          budget_per_rule)[0] for day in names))
    thresholds = np.array(cuts, dtype=np.float64)
    for day in names:
        raw = captures[day]
        triggered = raw.values >= thresholds
        if joint:
            hit = triggered.any(axis=1).mean()
            if hit > budget:
                raise RuntimeError(f"Reference false-alert budget exceeded: {day}")
        elif (triggered.mean(axis=0) > budget).any():
            raise RuntimeError(f"Reference false-alert budget exceeded: {day}")
    return thresholds


def row_for(y, alarm):
    totals = counts(y, alarm)
    return {**totals, **rates(totals)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cic_burst_detector"))
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--max-fpr", type=float, default=0.001)
    args = parser.parse_args(argv)
    if args.chunksize < 1 or not 0 <= args.max_fpr < 1:
        parser.error("Require positive chunksize and 0 <= max-fpr < 1")
    folder = args.output_dir
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    baseline = {}
    for day in CALIBRATION["all_reference_days"]:
        baseline[day] = build_capture(args.input_dir / f"{day}.csv", "normal", args.chunksize)
        print("Reference", day, baseline[day].meta, flush=True)
    policies = {name: {"simple": calibrate(baseline, names, args.max_fpr, joint=False),
                       "union": calibrate(baseline, names, args.max_fpr, joint=True)}
                for name, names in CALIBRATION.items()}
    frozen = {"rules": RULES, "max_fpr": args.max_fpr, "calibration_sets": CALIBRATION,
              "reference": {day: values.meta for day, values in baseline.items()},
              "thresholds": {name: {key: value.tolist() for key, value in models.items()}
                             for name, models in policies.items()}, "test": TEST,
              "script_sha256": sha256(__file__)}
    write_json(folder / "frozen.json", frozen)
    print("Burst thresholds frozen. Reading test days.", flush=True)
    results, input_hashes = [], {}
    for day, attack in TEST.items():
        start = perf_counter()
        held = build_capture(args.input_dir / f"{day}.csv", attack, args.chunksize)
        input_hashes[day] = held.meta
        for name, thresholds in policies.items():
            triggered = held.values >= thresholds["simple"]
            for index, rule in enumerate(RULES):
                results.append({"day": day, "attack_type": attack, "calibration": name, "rule": rule,
                                **row_for(held.y, triggered[:, index])})
            alarm = (held.values >= thresholds["union"]).any(axis=1)
            results.append({"day": day, "attack_type": attack, "calibration": name, "rule": "union",
                            **row_for(held.y, alarm)})
        print("Test", day, held.meta, round(perf_counter() - start, 1), "seconds", flush=True)
    table = pd.DataFrame(results)
    table.to_csv(folder / "results.csv", index=False)
    write_json(folder / "results_manifest.json", {"test": input_hashes, "frozen_sha256": sha256(folder / "frozen.json")})
    print(table[["day", "calibration", "rule", "tp", "fp", "recall", "false_positive_rate"]].to_string(index=False),
          flush=True)


if __name__ == "__main__":
    main()
