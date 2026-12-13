"""Перенести метки Zeek из IoT-23 на потоки, выделенные из той же записи пакетов."""

from __future__ import annotations

import argparse
import ipaddress
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from train_models import sha256, write_json


@lru_cache(maxsize=131072)
def address(value):
    return ipaddress.ip_address(value).packed


def flow_key(protocol, source, source_port, destination, destination_port):
    if protocol not in (6, 17) or source_port == "-" or destination_port == "-":
        return None
    endpoints = sorted(((address(source), int(source_port)), (address(destination), int(destination_port))))
    return protocol, *endpoints


def read_zeek(path):
    reference = defaultdict(list)
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip().split("\t", 20)
            protocol = {"tcp": 6, "udp": 17}.get(fields[6])
            identity = flow_key(protocol, fields[2], fields[3], fields[4], fields[5])
            category, detail = fields[20].split()[-2:]
            if detail == "PartOfAHorizontalPortScan":
                detail = "Horizontal Port Scan"
            label = "BENIGN" if category == "Benign" else f"IoT-23 {detail}"
            counts[label] += 1
            if identity is not None:
                reference[identity].append((float(fields[0]), label))
    return reference, counts


def align(frame, reference):
    endpoint_fields = ["Protocol", "Src IP", "Src Port", "Dst IP", "Dst Port"]
    keys = [flow_key(*row) for row in frame[endpoint_fields].itertuples(index=False, name=None)]
    starts = pd.to_datetime(frame.Timestamp, format="mixed", errors="raise")
    if starts.isna().any():
        raise ValueError("Every flow must have a valid start timestamp")
    seconds = starts.to_numpy(dtype="datetime64[us]").view(np.int64) / 1e6
    counts = Counter(keys)
    anchored = Counter(round(matches[0][0] - starts_at) for key, starts_at in zip(keys, seconds)
                       if counts[key] == 1 and len(matches := reference.get(key, ())) == 1)
    supported = anchored.most_common(2)
    if not supported or (len(supported) == 2 and supported[0][1] == supported[1][1]):
        raise ValueError("No unambiguous offset between CICFlowMeter and Zeek timestamps")
    offset, count = supported[0]
    labels = []
    for key, start, duration in zip(keys, seconds + offset, frame["Flow Duration"]):
        candidates = reference.get(key, ())
        exact = {label for time, label in candidates if abs(time - start) < 1}
        within = {label for time, label in candidates if start - 1 < time <= start + duration / 1e6 + 1}
        labels.append(next(iter(exact)) if len(exact) == 1 and exact == within else None)
    return labels, offset, count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("flows", "zeek", "pcap", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source", required=True, help="published capture page")
    args = parser.parse_args(argv)
    audit = args.output.with_name(f"{args.output.stem}_alignment.json")
    if args.output.exists() or audit.exists():
        parser.error("The output CSV and alignment report must have new paths")
    reference, reference_counts = read_zeek(args.zeek)
    frame = pd.read_csv(args.flows, dtype={"Timestamp": "string"}, low_memory=False)
    labels, offset, support = align(frame, reference)
    frame["Label"] = labels
    frame.to_csv(args.output, index=False)
    joined = Counter(label or "unmatched" for label in labels)
    write_json(audit, {"source": args.source, "offset_seconds": offset, "offset_support": support,
                       "method": "Bidirectional 5-tuple, start within one second, no conflicting labels within flow",
                       "zeek_labels": reference_counts, "flow_labels": joined,
                       "sha256": {path.name: sha256(path) for path in (args.zeek, args.pcap, args.flows, args.output)}})
    print(f"Transferred labels for {len(labels) - joined['unmatched']:,} of {len(labels):,} flows", flush=True)


if __name__ == "__main__":
    main()
