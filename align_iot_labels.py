"""Перенести опубликованные метки пакетов MQTTset или CSET в таблицы CICFlowMeter."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from train_models import sha256, write_json


HEADERS = ("frame.number", "frame.time_epoch", "ip.src", "ip.dst", "tcp.srcport", "tcp.dstport")
FLOW_HEADERS = ("Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Timestamp", "Flow Duration",
                "Total Fwd Packet", "Total Bwd packets")
UNKNOWN = "NeedManualLabel"


def header_rows(frame):
    frame = frame.dropna(subset=list(HEADERS)).copy()
    frame["frame.number"] = frame["frame.number"].astype("int64")
    times = frame["frame.time_epoch"].str.extract(r"^(\d+)\.(\d{1,9})$")
    frame["frame.time_epoch"] = (times[0].astype("int64") * 1_000_000
                                 + times[1].str.ljust(6, "0").str[:6].astype("int64"))
    for column in ("tcp.srcport", "tcp.dstport"):
        frame[column] = frame[column].astype("int64")
    return frame


def mqtt_labels(headers, annotation, attack, port):
    if zipfile.is_zipfile(annotation):
        with zipfile.ZipFile(annotation) as archive:
            member, = (entry for entry in archive.infolist() if not entry.is_dir())
            with archive.open(member) as stream:
                published = pd.read_csv(stream, usecols=HEADERS, dtype="string")
    else:
        published = pd.read_csv(annotation, usecols=HEADERS, dtype="string")
    published = header_rows(published).drop_duplicates()
    published = published.loc[(published["tcp.srcport"] == port) ^ (published["tcp.dstport"] == port)]
    relevant = (headers["tcp.srcport"] == port) ^ (headers["tcp.dstport"] == port)
    verified = headers.loc[relevant].merge(published, on=list(HEADERS), how="left", indicator=True,
                                           validate="one_to_one")
    matched = verified["_merge"] == "both"
    verified["packet_label"] = np.where(matched, attack, UNKNOWN)
    result = verified.set_index("frame.number")["packet_label"]
    labels = headers["frame.number"].map(result).fillna(UNKNOWN)
    return labels, {"published_service_packets": len(published), "matching_service_packets": int(matched.sum()),
                    "capture_service_packets": len(verified)}


def cset_labels(headers, annotation, attack, packet_count):
    published = pd.read_csv(annotation, sep=";", header=None, names=["frame", "attack"], dtype="int64")
    if (len(published) != packet_count or not np.array_equal(published.frame.to_numpy(), np.arange(1, packet_count + 1))
            or not published.attack.isin([0, 1]).all() or headers["frame.number"].max() > packet_count):
        raise ValueError("CSET labels must cover every frame of the matching original capture")
    by_id = published.set_index("frame").attack
    labels = headers["frame.number"].map(by_id).map({0: "BENIGN", 1: attack}).fillna(UNKNOWN)
    return labels, {"published_packets": packet_count, "published_attack_packets": int(published.attack.sum()),
                    "matching_tcp_packets": len(headers), "matching_attack_tcp_packets": int((labels == attack).sum())}


def flow_labels(flows, headers, attack):
    packets = defaultdict(list)
    for number, time, src, dst, sport, dport, label in headers.itertuples(index=False, name=None):
        origin, target = (src, sport), (dst, dport)
        pair = tuple(sorted((origin, target)))
        packets[pair].append((time, number, origin == pair[0], label))
    for pair, events in packets.items():
        events.sort()
        times = np.fromiter((event[0] for event in events), dtype=np.int64, count=len(events))
        packets[pair] = times, events

    labels = np.full(len(flows), UNKNOWN, dtype=object)
    counts = Counter()
    claimed = {}
    conflicts = set()
    starts = pd.to_datetime(flows.Timestamp, format="mixed", errors="coerce", utc=True)
    starts = starts.to_numpy(dtype="datetime64[us]").view(np.int64)
    for row, fields in enumerate(flows[list(FLOW_HEADERS)].itertuples(index=False, name=None)):
        src, dst, sport, dport, protocol, _, duration, fwd, bwd = fields
        start = starts[row]
        if protocol != 6 or start == np.iinfo(np.int64).min:
            counts["not_tcp_or_no_timestamp"] += 1
            continue
        origin, target = (src, sport), (dst, dport)
        pair = tuple(sorted((origin, target)))
        if pair not in packets:
            counts["no matching endpoints"] += 1
            continue
        end = start + duration
        times, events = packets[pair]
        left = times.searchsorted(start)
        right = times.searchsorted(end, side="right")
        selected = events[left:right]
        if (not selected or right - left != fwd + bwd or times[left] != start or times[right - 1] != end
                or sum(direction == (origin == pair[0]) for _, _, direction, _ in selected) != fwd):
            counts["packet boundaries or counts differ"] += 1
            continue
        for _, number, _, _ in selected:
            previous = claimed.setdefault(number, row)
            if previous != row:
                conflicts.update((previous, row))
        kinds = {record[3] for record in selected}
        if attack in kinds:
            labels[row] = attack
        elif kinds == {"BENIGN"}:
            labels[row] = "BENIGN"
    if conflicts:
        labels[list(conflicts)] = UNKNOWN
    counts["conflicting_flows"] = len(conflicts)
    return labels, dict(counts)


def run(args):
    flows = pd.read_csv(args.flows, low_memory=False)
    sources = [args.pcap, args.flows]
    if args.normalized_pcap is not None:
        sources.append(args.normalized_pcap)
    stats = {}
    if args.annotation is None:
        if args.attack is not None or args.headers is not None:
            raise ValueError("Attack runs require published packet annotations and header metadata")
        labels = np.full(len(flows), "BENIGN", dtype=object)
        method = "Publisher-designated legitimate capture or contiguous prefix"
        if args.capture_label is not None:
            relevant = (flows.Protocol == 6) & ((flows["Src Port"] == args.port) ^ (flows["Dst Port"] == args.port))
            if not relevant.any():
                raise ValueError("No service flows in the publisher-designated attack capture")
            labels = np.where(relevant, args.capture_label, UNKNOWN)
            method = "Publisher designates all recorded service packets as attack traffic"
    else:
        if args.headers is None or not args.attack:
            raise ValueError("Annotated runs require header metadata and a category name")
        sources.extend((args.headers, args.annotation))
        headers = pd.read_csv(args.headers, sep="\t", usecols=HEADERS, dtype="string")
        headers = header_rows(headers)[list(HEADERS)]
        if not headers["frame.number"].is_unique:
            raise ValueError("Header export contains repeated packet numbers")
        if args.packet_count is None:
            packet_labels, stats = mqtt_labels(headers, args.annotation, args.attack, args.port)
            method = "Exact MQTTset CSV frame number, IPv4/TCP endpoints, and microsecond capture time"
        else:
            packet_labels, stats = cset_labels(headers, args.annotation, args.attack, args.packet_count)
            method = "Published CSET frame labels, exact frame count and verified original capture"
        headers["packet_label"] = packet_labels
        labels, unmatched = flow_labels(flows, headers, args.attack)
        stats.update(unmatched)
        if not (labels != UNKNOWN).any():
            raise ValueError("The published records did not verify any flow")
    flows["Label"] = labels
    service_rows = (flows.Protocol == 6) & ((flows["Src Port"] == args.port) ^ (flows["Dst Port"] == args.port))
    flows.to_csv(args.output, index=False)
    inventory = {"method": method, "sources": {str(path): sha256(path) for path in sources},
                 "labelled_csv_sha256": sha256(args.output), "rows": dict(Counter(labels)),
                 "service_port": args.port, "service_rows": dict(Counter(labels[service_rows.to_numpy()])),
                 "alignment": stats}
    write_json(args.output.with_suffix(".json"), inventory)
    print(args.output.name, inventory["rows"], inventory["service_rows"], stats, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pcap", "flows", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--headers", type=Path)
    parser.add_argument("--normalized-pcap", type=Path, help="Link-layer conversion used for CICFlowMeter")
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--attack")
    parser.add_argument("--capture-label", help="Attack category when the publisher labels the entire capture")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--packet-count", type=int, help="Full packet count of a CSET capture, including non-TCP frames")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Require a valid service port")
    if args.capture_label is not None and (args.annotation or not args.capture_label.strip()):
        parser.error("Use a nonempty whole-capture category independently of packet annotations")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a new output file")
    run(args)


if __name__ == "__main__":
    main()
