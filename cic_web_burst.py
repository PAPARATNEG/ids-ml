"""Оценить повторы веб-потоков с порогами, настроенными на отдельных днях с обычным трафиком."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from botnet_experiment import threshold_for_fpr
from cic_cross_dataset import CORE_2017, header_mapping, normalize_label
from cic_traffic_history import earlier_counts
from cicids_all_days import counts, rates
from train_models import read_json, sha256, write_json

WEB_PORTS = (80, 443, 8000, 8080, 8443)
WINDOWS = (5, 30, 60)
GROUPS = ("sender_shape", "receiver_shape", "pair_shape")
FEATURES = tuple(f"web_{group}_{duration}s" for group in GROUPS for duration in WINDOWS)
REFERENCE = ("monday", "tuesday", "thursday")
TEST = (("2017_hulk", 2017, "wednesday.csv", "hulk"), ("2017_ddos", 2017, "friday.csv", "ddos"),
        ("2018_ddos", 2018, "cse2018_ddos_2018-02-20.csv", "ddos"))
PRIMARY = "web_pair_shape_30s"
BUDGETS = (0.001, 0.0005, 0.00025)


@dataclass
class Observed:
    x: np.ndarray
    y: np.ndarray
    meta: dict


def shape_keys(frame, values, port):
    total_packets = values[:, 2] + values[:, 3]
    total_bytes = values[:, 4] + values[:, 5]
    packet_bin = np.floor(np.log2(1 + total_packets)).astype(np.int64)
    byte_bin = np.floor(np.log2(1 + total_bytes)).astype(np.int64)
    shape = (packet_bin << 6) | byte_bin
    data = pd.DataFrame({"src": frame["Src IP"].str.strip().to_numpy(),
                         "dst": frame["Dst IP"].str.strip().to_numpy(),
                         "port": port.astype(np.int64), "shape": shape})
    for columns in (("src", "port", "shape"), ("dst", "port", "shape"), ("src", "dst", "port", "shape")):
        yield pd.util.hash_pandas_object(data[list(columns)], index=False).to_numpy(dtype=np.uint64)


def capture_frame(path, year, attack, schema, chunksize):
    common = list(CORE_2017)
    if year == 2018:
        mapping, _ = header_mapping(schema, path)
        common = [mapping[name] for name in CORE_2017]
    columns = [*common, "Timestamp", "Src IP", "Dst IP", "Dst Port", "Label"]
    if year == 2017:
        columns.extend(("Flow Bytes/s", "Flow Packets/s"))
    timestamps, classifications, web_positions = [], [], []
    raw_keys = {name: [] for name in GROUPS}
    audit = Counter()
    for frame in pd.read_csv(path, usecols=columns, dtype={key: "string" for key in (
            "Timestamp", "Src IP", "Dst IP", "Label")}, chunksize=chunksize, low_memory=False):
        audit["raw_rows"] += len(frame)
        timestamp = pd.to_datetime(frame["Timestamp"], format="mixed", dayfirst=year == 2018, errors="coerce")
        x = frame[common].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        port = pd.to_numeric(frame["Dst Port"], errors="coerce").to_numpy(dtype=np.float64)
        usable = (timestamp.notna().to_numpy() & np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1)
                  & (x <= 1e15).all(axis=1) & (x[:, 0] <= 255))
        if year == 2017:
            raw_rate = frame[["Flow Bytes/s", "Flow Packets/s"]].apply(pd.to_numeric, errors="coerce").to_numpy(
                dtype=np.float64)
            usable &= np.isfinite(raw_rate).all(axis=1)
        usable_pos = np.flatnonzero(usable)
        labels = normalize_label(frame["Label"].iloc[usable_pos])
        target = (labels == attack) & (attack != "normal")
        if year == 2018 and attack == "ddos":
            target &= x[usable_pos, 0] == 6
        y = np.select((target, labels == "normal"), (1, 0), default=-1).astype(np.int8)
        classifications.append(y)

        web = ((x[usable_pos, 0] == 6) & np.isin(port[usable_pos], WEB_PORTS)
               & frame["Src IP"].iloc[usable_pos].fillna("").str.strip().ne("").to_numpy()
               & frame["Dst IP"].iloc[usable_pos].fillna("").str.strip().ne("").to_numpy())
        row_numbers = usable_pos[web]
        if len(row_numbers):
            raw_start = timestamp.to_numpy(dtype="datetime64[us]").view(np.int64)[row_numbers]
            timestamps.append((raw_start + np.rint(x[row_numbers, 1]).astype(np.int64)) // 1_000_000)
            web_positions.append(np.flatnonzero(web) + audit["usable_rows"])
            for name, keys in zip(GROUPS, shape_keys(frame.iloc[row_numbers], x[row_numbers], port[row_numbers])):
                raw_keys[name].append(keys)
        audit["usable_rows"] += len(usable_pos)
    all_y = np.concatenate(classifications)
    known = np.flatnonzero(all_y >= 0)
    positions = np.concatenate(web_positions) if web_positions else np.empty(0, dtype=np.int64)
    queries = np.flatnonzero(all_y[positions] >= 0)
    values = np.zeros((len(known), len(FEATURES)), dtype=np.float32)
    if len(queries):
        times = np.concatenate(timestamps)
        history = [earlier_counts(times, np.concatenate(raw_keys[name]), queries, WINDOWS) for name in GROUPS]
        values[np.searchsorted(known, positions[queries])] = np.column_stack(history)
    y = all_y[known]
    return Observed(values, y, {**dict(audit), "web_context_rows": len(positions),
                                "normal": int((y == 0).sum()), "attack": int((y == 1).sum()),
                                "web_attacks_in_scope": int((all_y[positions] == 1).sum()), "sha256": sha256(path)})


def calibrate(references, budget):
    def per_profile(profile_budget):
        thresholds = np.array([max(threshold_for_fpr(ref.y, ref.x[:, i].astype(np.float64), profile_budget)[0]
                                   for ref in references) for i in range(len(FEATURES))], dtype=np.float64)
        return thresholds

    individual = np.maximum(1, per_profile(budget))
    joint = np.maximum(1, per_profile(budget / len(FEATURES)))
    for ref in references:
        if (ref.x >= individual).mean(axis=0).max() > budget or (ref.x >= joint).any(axis=1).mean() > budget:
            raise RuntimeError("Budget exceeded on a normal reference day")
    return individual, joint


def evaluate(capture, individual, joint):
    output = []
    alert = capture.x >= individual
    for i, key in enumerate(FEATURES):
        row = counts(capture.y, alert[:, i])
        output.append({"rule": key, **row, **rates(row)})
    row = counts(capture.y, (capture.x >= joint).any(axis=1))
    output.append({"rule": "union", **row, **rates(row)})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input17", type=Path, required=True)
    parser.add_argument("--input18", type=Path, default=Path("data_cse2018"))
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cic_web_burst"))
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args(argv)
    if args.chunksize < 1:
        parser.error("Require positive chunksize")
    folder = args.output_dir
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    schema = read_json(args.schema)["features"]
    reference = {name: capture_frame(args.input17 / f"{name}.csv", 2017, "normal", schema, args.chunksize)
                 for name in REFERENCE}
    profiles = {budget: calibrate(list(reference.values()), budget) for budget in BUDGETS}
    frozen = {"feature_order": FEATURES, "web_ports": WEB_PORTS, "window_seconds": WINDOWS,
              "primary_rule": PRIMARY, "primary_calibration_budget": 0.0005,
              "reference": {key: value.meta for key, value in reference.items()},
              "thresholds": {str(budget): {"individual": thresholds[0].tolist(), "union": thresholds[1].tolist()}
                             for budget, thresholds in profiles.items()}, "planned_tests": TEST,
              "script_sha256": sha256(__file__)}
    write_json(folder / "frozen.json", frozen)
    print("Web recurrence rules frozen. Reading test captures.", flush=True)
    result, metadata = [], {}
    for name, year, file, group in TEST:
        start = perf_counter()
        held = capture_frame((args.input17 if year == 2017 else args.input18) / file,
                             year, group, schema, args.chunksize)
        metadata[name] = held.meta
        for budget, values in profiles.items():
            for row in evaluate(held, *values):
                result.append({"test": name, "calibration_budget": budget, **row})
        pd.DataFrame(result).to_csv(folder / "results.csv", index=False)
        print(name, held.meta, round(perf_counter() - start, 1), "seconds", flush=True)
    write_json(folder / "results_manifest.json", {"test": metadata, "frozen_sha256": sha256(folder / "frozen.json")})
    table = pd.DataFrame(result)
    main_rows = table[table["rule"].isin((PRIMARY, "union"))]
    print(main_rows[["test", "calibration_budget", "rule", "tp", "fp", "recall", "false_positive_rate"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
