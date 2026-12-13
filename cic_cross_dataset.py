"""Проверить совместимость схем CIC и перенос детектора DDoS/Hulk с 2018 на 2017 год."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from botnet_experiment import threshold_for_fpr
from cicids_all_days import counts, load_day, rates
from train_models import read_json, sha256, write_json

CORE_2017 = ("Protocol", "Flow Duration", "Total Fwd Packet", "Total Bwd packets",
             "Total Length of Fwd Packet", "Total Length of Bwd Packet")
SCAN_FIELDS = (*CORE_2017, "Flow Packets/s", "Flow Bytes/s")
FEATURES = ("protocol", "duration_us", "packets_total", "packets_min_direction", "payload_bytes_total",
            "payload_bytes_min_direction", "packet_balance", "byte_balance", "payload_per_packet",
            "packets_per_second", "payload_bytes_per_second")
ALIASES = {
    "Total Fwd Packet": "Tot Fwd Pkts", "Total Bwd packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packet": "TotLen Fwd Pkts", "Total Length of Bwd Packet": "TotLen Bwd Pkts",
    "Flow Bytes/s": "Flow Byts/s", "Flow Packets/s": "Flow Pkts/s",
    "Packet Length Variance": "Pkt Len Var", "Average Packet Size": "Pkt Size Avg",
    "CWR Flag Count": "CWE Flag Count", "Fwd Act Data Pkts": "Fwd Act Data Pkts",
    "FWD Init Win Bytes": "Init Fwd Win Byts", "Bwd Init Win Bytes": "Init Bwd Win Byts",
}
for direction in ("Fwd", "Bwd"):
    ALIASES.update({f"{direction} Packet Length {item}": f"{direction} Pkt Len {item}"
                    for item in ("Min", "Max", "Mean", "Std")})
    ALIASES.update({f"{direction} IAT Total": f"{direction} IAT Tot",
                    f"{direction} Header Length": f"{direction} Header Len",
                    f"{direction} Segment Size Avg": f"{direction} Seg Size Avg",
                    f"{direction} Packets/s": f"{direction} Pkts/s",
                    f"{direction} Bytes/Bulk Avg": f"{direction} Byts/b Avg",
                    f"{direction} Packet/Bulk Avg": f"{direction} Pkts/b Avg",
                    f"{direction} Bulk Rate Avg": f"{direction} Blk Rate Avg",
                    f"Subflow {direction} Packets": f"Subflow {direction} Pkts",
                    f"Subflow {direction} Bytes": f"Subflow {direction} Byts"})
ALIASES.update({f"Packet Length {name}": f"Pkt Len {name}" for name in ("Min", "Max", "Mean", "Std")})
ALIASES.update({f"{name} Flag Count": f"{name} Flag Cnt" for name in ("FIN", "SYN", "RST", "PSH", "ACK", "URG", "ECE")})
TEST_DAYS = {"wednesday": "hulk", "friday": "ddos"}


def header_mapping(features, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    lookup = {name.strip().casefold(): name for name in header}
    if not header or len(lookup) != len(header):
        raise ValueError(f"Empty or duplicate header: {path}")
    result = {}
    for field in features:
        alias = ALIASES.get(field, field)
        result[field] = lookup.get(field.casefold(), lookup.get(alias.casefold()))
    if not all(result.get(field) for field in SCAN_FIELDS) or "label" not in lookup:
        raise ValueError(f"Required feature or label column missing in {path}")
    return result, lookup["label"]


def normalize_label(labels):
    values = labels.astype("string").fillna("").str.strip().str.lower()
    attempted = values.str.contains("attempted", regex=False)
    hulk = values.str.replace(r"[-_]+", " ", regex=True).str.fullmatch(r"dos(?:\s+attacks?)?\s+hulk")
    return np.select([values.eq("benign"), (~attempted & hulk),
                      (~attempted & values.str.startswith("ddos"))], ["normal", "hulk", "ddos"], default="exclude")


def core_features(raw):
    protocol, duration, pf, pb, bf, bb = raw.astype(np.float64, copy=False).T
    packets = pf + pb
    payload = bf + bb
    min_packets = np.minimum(pf, pb)
    min_payload = np.minimum(bf, bb)
    safe_duration = np.maximum(1, duration)
    x = np.column_stack((protocol, duration, packets, min_packets, payload, min_payload,
                         min_packets / np.maximum(1, packets), min_payload / np.maximum(1, payload),
                         payload / np.maximum(1, packets), packets * 1e6 / safe_duration,
                         payload * 1e6 / safe_duration))
    return np.ascontiguousarray(x, dtype=np.float32)


def rate_check(raw, stored, accum):
    _, duration, pf, pb, bf, bb = raw.T
    for name, reference, total in (("packet_rate", stored[:, 0], pf + pb), ("payload_rate", stored[:, 1], bf + bb)):
        eligible = (duration > 0) & np.isfinite(reference) & (total > 0)
        recomputed = total[eligible] * 1e6 / duration[eligible]
        accum[f"{name}_tested"] += int(eligible.sum())
        accum[f"{name}_agreed"] += int(np.isclose(recomputed, reference[eligible], rtol=0.005, atol=0.01).sum())


class Sample:
    """Сохранить строки с наименьшими случайными приоритетами по всему обучающему файлу."""

    def __init__(self, limit):
        self.limit = limit
        self.blocks = {}

    def add(self, group, x, priority):
        if not len(x):
            return
        if group in self.blocks:
            x_old, priority_old = self.blocks[group]
            x = np.concatenate((x_old, x))
            priority = np.concatenate((priority_old, priority))
        if self.limit is not None and len(priority) > self.limit:
            idx = np.argpartition(priority, self.limit - 1)[:self.limit]
            x, priority = x[idx], priority[idx]
        self.blocks[group] = x, priority

    def result(self):
        return {key: block[0] for key, block in self.blocks.items()}


def source_frame(path, mapping, label, chunksize, limit, seed, *, ddos_tcp_only=False):
    rng = np.random.default_rng(seed)
    sample = Sample(limit)
    stats, raw_counts, eligible = Counter(), Counter(), Counter()
    fields = [mapping[name] for name in SCAN_FIELDS]
    for frame in pd.read_csv(path, usecols=fields + [label], dtype={label: "string"},
                             chunksize=chunksize, low_memory=False):
        stats["raw_rows"] += len(frame)
        priority = rng.random(len(frame))
        raw_counts.update(frame[label].fillna("").str.strip().value_counts().to_dict())
        groups = normalize_label(frame[label])
        relevant = groups != "exclude"
        stats["other_label_rows"] += int((~relevant).sum())
        numeric = frame.loc[relevant, fields].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        raw = numeric[:, :len(CORE_2017)]
        good = (np.isfinite(raw) & (raw >= 0) & (raw <= 1e15)).all(axis=1)
        stats["invalid_core_rows"] += int((~good).sum())
        if ddos_tcp_only:
            non_tcp = good & (groups[relevant] == "ddos") & (raw[:, 0] != 6)
            stats["ddos_non_tcp_rows_excluded"] += int(non_tcp.sum())
            good &= ~non_tcp
        groups, priority = groups[relevant][good], priority[relevant][good]
        rate_check(raw[good], numeric[good, len(CORE_2017):], stats)
        x = core_features(raw[good])
        for group in ("normal", "hulk", "ddos"):
            mask = groups == group
            eligible[group] += int(mask.sum())
            sample.add(group, x[mask], priority[mask])
    parts = sample.result()
    return parts, {**dict(stats), "label_counts_raw": dict(raw_counts), "eligible": dict(eligible),
                   "used": {name: len(x) for name, x in parts.items()}, "sha256": sha256(path)}


def matrix(parts, *, require_attacks=True):
    if "normal" not in parts or (require_attacks and not any(name != "normal" for name in parts)):
        raise ValueError("Both normal and target-attack flows are required")
    x = np.concatenate(list(parts.values()))
    group = np.concatenate([np.repeat(name, len(values)) for name, values in parts.items()])
    return x, (group != "normal").astype(np.int8), group


def metrics(y, labels, score, threshold, scope):
    prediction = score >= threshold
    row = {"scope": scope, "threshold": threshold, **counts(y, prediction)}
    row.update(rates(row))
    groups = []
    for name in sorted(set(labels) - {"normal"}):
        selection = labels == name
        total, detected = int(selection.sum()), int((prediction & selection).sum())
        groups.append({"scope": scope, "category": name, "flows": total,
                       "detected": detected, "missed": total - detected, "recall": detected / total})
    return row, groups


def run(args):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    features_2017 = read_json(args.schema)["features"]
    sources = read_json(args.sources)
    if (len(features_2017) != 82 or len(set(features_2017)) != 82
            or len({row["file"] for row in sources}) != len(sources)
            or len({row["date"] for row in sources}) != len(sources)
            or {row["role"] for row in sources} != {"train", "validation"}):
        raise ValueError("Expected 82 distinct features and separate 2018 training/validation days")
    maps = {row["file"]: header_mapping(features_2017, args.input18 / row["file"]) for row in sources}
    feature_rows = []
    for name in features_2017:
        present = all(mapping.get(name) for mapping, _ in maps.values())
        purpose = ("core_input" if name in CORE_2017 else "unit_check_recomputed" if name in SCAN_FIELDS
                   else "header_match_only" if present else "missing_in_at_least_one_2018_file")
        feature_rows.append({"cicids2017_feature": name, "status": purpose,
                             **{row["date"]: maps[row["file"]][0].get(name) for row in sources}})
    pd.DataFrame(feature_rows).to_csv(output / "feature_mapping.csv", index=False)
    manifest = {"status": "running", "version_2018": "Original AWS public CSVs", "schema_2017": str(args.schema),
                "feature_inputs": CORE_2017, "derived_features": FEATURES,
                "max_fpr_on_validation": args.max_fpr, "train_cap_per_label_per_file": args.train_cap,
                "jobs": args.jobs, "test_scope": TEST_DAYS, "sources": sources, "inputs_2018": {},
                "inputs_2017": {}, "script_sha256": sha256(__file__)}
    stats = []
    groups = []
    try:
        train_parts, valid_parts = {}, {}
        for i, row in enumerate(sources):
            file = row["file"]
            mapping, label = maps[file]
            limit = args.train_cap if row["role"] == "train" else None
            parts, audit = source_frame(args.input18 / file, mapping, label, args.chunksize, limit, 42 + i,
                                        ddos_tcp_only=row.get("ddos_tcp_only", False))
            expected = {"DoS Hulk": "hulk", "DDoS": "ddos", "BENIGN": "normal"}[row["expected"]]
            if expected not in parts or "normal" not in parts:
                raise ValueError(f"Expected class {expected} and normal traffic in {file}")
            if row["role"] == "validation":
                parts = {"normal": parts["normal"]}
            manifest["inputs_2018"][file] = audit
            destination = train_parts if row["role"] == "train" else valid_parts
            for name, values in parts.items():
                destination.setdefault(name, []).append(values)
            print(file, "eligible", audit["eligible"], "used", audit["used"], flush=True)
        if not {"normal", "hulk", "ddos"} <= set(train_parts):
            raise ValueError("Training requires normal flows and both attack categories")
        train_x, train_y, train_group = matrix({key: np.concatenate(parts) for key, parts in train_parts.items()})
        manifest["training_rows_by_category"] = pd.Series(train_group).value_counts().to_dict()
        valid_x, valid_y, valid_group = matrix({key: np.concatenate(parts) for key, parts in valid_parts.items()},
                                               require_attacks=False)
        model = lgb.LGBMClassifier(n_estimators=320, learning_rate=0.05, num_leaves=31,
                                   min_child_samples=40, reg_lambda=2, class_weight="balanced",
                                   n_jobs=args.jobs, random_state=42, deterministic=True,
                                   force_col_wise=True, verbosity=-1)
        start = perf_counter()
        model.fit(pd.DataFrame(train_x, columns=FEATURES), train_y)
        manifest["fit_seconds"] = perf_counter() - start
        valid_score = model.predict_proba(pd.DataFrame(valid_x, columns=FEATURES))[:, 1]
        threshold, allowed = threshold_for_fpr(valid_y, valid_score, args.max_fpr)
        row, by_label = metrics(valid_y, valid_group, valid_score, threshold, "2018_validation_normal")
        if row["fp"] > allowed:
            raise RuntimeError("Validation exceeds its false-alert budget")
        stats.append(row)
        groups.extend(by_label)
        bundle = {"model": model, "model_features": FEATURES, "raw_inputs_2017": CORE_2017,
                  "threshold": threshold, "task": "DDoS and DoS Hulk vs BENIGN"}
        joblib.dump(bundle, output / "model.joblib", compress=3)
        manifest.update(threshold=threshold, model_sha256=sha256(output / "model.joblib"),
                        allowed_validation_false_alerts=allowed, status="model_frozen")
        write_json(output / "manifest.json", manifest)
        print("Model frozen. Reading 2017 for a separate historical transfer evaluation.", flush=True)

        columns = [features_2017.index(name) for name in CORE_2017]
        rate_columns = [features_2017.index(name) for name in SCAN_FIELDS[len(CORE_2017):]]
        for day_name, category in TEST_DAYS.items():
            day, audit = load_day(args.input17 / f"{day_name}.csv", features_2017, args.chunksize)
            label = normalize_label(pd.Series(day.labels))
            keep = (label == category) | (label == "normal")
            raw = day.x[keep][:, columns]
            if (raw < 0).any():
                raise ValueError(f"Negative core input in 2017 {day_name}")
            rate_consistency = Counter()
            rate_check(raw.astype(np.float64), day.x[keep][:, rate_columns], rate_consistency)
            x = core_features(raw)
            y, test_group = day.y[keep], label[keep]
            score = model.predict_proba(pd.DataFrame(x, columns=FEATURES))[:, 1]
            row, by_label = metrics(y, test_group, score, threshold, f"2017_{day_name}")
            stats.append(row)
            groups.extend(by_label)
            manifest["inputs_2017"][day_name] = {**audit, "other_attack_rows_excluded": int((~keep).sum()),
                                                 "rate_checks": dict(rate_consistency)}
        pd.DataFrame(stats).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(groups).to_csv(output / "attack_metrics.csv", index=False)
        manifest["status"] = "completed"
        print(pd.DataFrame(stats).to_string(index=False), flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(output / "manifest.json", manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input18", type=Path, default=Path("data_cse2018"))
    parser.add_argument("--input17", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=Path("cse2018_sources.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cic_cross_dataset"))
    parser.add_argument("--max-fpr", type=float, default=0.001)
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--train-cap", type=int, default=200_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if min(args.chunksize, args.train_cap, args.jobs) < 1 or not 0 <= args.max_fpr < 1:
        parser.error("Require 0 <= max-fpr < 1 and positive chunk, train cap, and job counts")
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
