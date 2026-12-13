"""Найти признаки необычной рассылки SMTP и ошибок DNS в сохранённых захватах."""

from collections import Counter, defaultdict, deque
from decimal import Decimal
from itertools import groupby
import subprocess

import numpy as np
import pandas as pd

from cicids_context import field_hash, previous_distinct
from ids_flow_rules import completion_times, scan
from ids_windows_profile import ENDPOINTS


CONTEXT = "botnet_service_context"
DNS_FAILURES = "ipv4_dns_failure_burst"
PORT_LABELS = {25: "smtp", 53: "dns", 80: "http"}
MICROSECOND = 1_000_000
EVIDENCE_TTL = 600 * MICROSECOND
SMTP_MIN_DESTINATIONS = 16
SCAN_MIN_DESTINATIONS = 4
FLOW_COLUMNS = (*ENDPOINTS, "Flow Duration", "Total Fwd Packet", "Total Bwd packets",
                "Total Length of Fwd Packet", "Total Length of Bwd Packet", "SYN Flag Count")
DNS_FIELDS = ("frame.time_epoch", "ip.dst", "udp.dstport", "ip.src", "udp.srcport",
              "dns.time", "dns.flags.rcode", "dns.qry.name", "dns.qry.type")


def seen_recently(frame, completed, rows, evidence):
    query = pd.DataFrame({"row": rows, "source": frame["Src IP"].iloc[rows].to_numpy(), "time": completed[rows]})
    observed = pd.DataFrame({"source": frame["Src IP"].iloc[evidence].to_numpy(), "time": completed[evidence],
                             "observed": True})
    joined = pd.merge_asof(query.sort_values("time"), observed.sort_values("time"), on="time", by="source",
                           tolerance=EVIDENCE_TTL, allow_exact_matches=False)
    return joined.loc[joined.observed.eq(True), "row"].to_numpy(dtype=np.int64)


def service_context(frame):
    completed, valid = completion_times(frame)
    proto, port = frame.Protocol, frame["Dst Port"]
    target = np.flatnonzero(valid & ((proto.eq(6) & port.isin([25, 80])) | (proto.eq(17) & port.eq(53))))
    smtp = np.flatnonzero(valid & proto.eq(6) & port.eq(25) & frame["Total Bwd packets"].gt(0)
                          & frame["Total Length of Bwd Packet"].between(1, 128))
    if not len(smtp) or not len(target):
        return np.empty(0, dtype=np.int64)

    part = frame.iloc[smtp]
    fanout = previous_distinct(completed[smtp], field_hash(part, ("Src IP",)), field_hash(part, ("Dst IP",)),
                               (EVIDENCE_TTL,))[:, 0]
    smtp_evidence = smtp[fanout >= SMTP_MIN_DESTINATIONS]
    scans = scan(frame, completed, valid & ~port.isin(PORT_LABELS))
    scan_evidence = scans.rows[scans.features[:, 0] >= SCAN_MIN_DESTINATIONS]
    if not len(smtp_evidence) or not len(scan_evidence):
        return np.empty(0, dtype=np.int64)
    supported = seen_recently(frame, completed, target, smtp_evidence)
    return seen_recently(frame, completed, supported, scan_evidence)


def failed_dns(tshark, capture):
    command = [str(tshark), "-n", "-r", str(capture), "-Y",
               "ip && !ipv6 && udp.srcport == 53 && dns.flags.response == 1 && dns.time",
               "-T", "fields", "-E", "occurrence=f"]
    for field in DNS_FIELDS:
        command.extend(("-e", field))
    result = subprocess.run(command, check=False, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError(f"TShark не смог разобрать IPv4 DNS в {capture.name}.")
    observations = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != len(DNS_FIELDS) or not all(parts):
            continue
        stamp, client, sport, resolver, dport, elapsed, code, name, kind = parts
        labels = name.lower().rstrip(".").split(".")
        if kind not in ("1", "28") or len(labels) < 2 or labels[-1] == "arpa":
            continue
        now = Decimal(stamp)
        query_start = now - Decimal(elapsed)
        identity = (client, int(sport), resolver, int(dport), int(query_start * MICROSECOND))
        zone = ".".join(labels[-2:]) if code == "3" else ""
        observations.append((int(now * MICROSECOND), identity, zone))
    return failure_bursts(observations)


def failure_bursts(observations, seconds=300, minimum=16):
    """Требовать отрицательные ответы для разных запросов, чтобы отфильтровать повторы по одной зоне."""
    expiry = deque()
    failures = defaultdict(Counter)
    totals = Counter()
    negatives = Counter()
    reported = set()
    seen = set()
    for now, entries in groupby(sorted(observations), key=lambda row: row[0]):
        while expiry and expiry[0][0] < now - seconds * MICROSECOND:
            _, identity, zone = expiry.popleft()
            seen.remove(identity)
            group = identity[0], identity[2]
            totals[group] -= 1
            if not totals[group]:
                del totals[group]
            if zone:
                failures[group][zone] -= 1
                negatives[group] -= 1
                if not failures[group][zone]:
                    del failures[group][zone]
                if not negatives[group]:
                    del negatives[group]
                    del failures[group]
        batch = []
        for _, identity, zone in entries:
            if identity in seen:
                continue
            seen.add(identity)
            batch.append((identity, zone))
            group = identity[0], identity[2]
            if zone and len(failures.get(group, ())) >= minimum and negatives[group] * 10 >= totals[group] * 9:
                reported.add(identity)
        for identity, zone in batch:
            group = identity[0], identity[2]
            if zone:
                failures[group][zone] += 1
                negatives[group] += 1
            totals[group] += 1
            expiry.append((now, identity, zone))
    return reported


def dns_indices(frame, flagged):
    if not flagged:
        return []
    scope = frame.Protocol.eq(17) & frame["Dst Port"].eq(53)
    subset = frame.loc[scope, list(ENDPOINTS)]
    times = pd.to_datetime(subset.Timestamp, format="mixed", errors="coerce", utc=True)
    micros = times.to_numpy(dtype="datetime64[us]").view("int64")
    indices = {}
    counts = Counter()
    for row, stamp in zip(subset.itertuples(index=True, name=None), micros):
        index, _, src, sport, dst, dport, _ = row
        identity = src, sport, dst, dport, stamp
        if identity in flagged:
            counts[identity] += 1
            indices[identity] = index
    return [indices[identity] for identity, count in counts.items() if count == 1]


def append_alerts(capture, flows, alerts, tshark, eligible):
    frame = pd.read_csv(flows, usecols=FLOW_COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    previous = pd.read_csv(alerts, keep_default_na=False)
    if len(frame) != len(eligible) or previous.row_index.duplicated().any():
        raise ValueError("Invalid flow coverage or alert journal")

    context_rows = set(service_context(frame))
    dns_rows = set(dns_indices(frame, failed_dns(tshark, capture)))
    new = sorted(row for row in (context_rows | dns_rows).difference(previous.row_index) if eligible[row])
    if new:
        tags = ["|".join(kind for kind, members in ((CONTEXT, context_rows), (DNS_FAILURES, dns_rows)) if row in members)
                for row in new]
        extra = frame.loc[new, list(ENDPOINTS)].assign(capture=flows.stem, detectors=tags, row_index=new)
        merged = pd.concat((previous, extra[previous.columns]), ignore_index=True).sort_values("row_index", kind="stable")
        pending = alerts.with_suffix(".services.tmp")
        try:
            merged.to_csv(pending, index=False)
            pending.replace(alerts)
        finally:
            pending.unlink(missing_ok=True)
    return {"new_alerts": len(new), "context_candidates": len(context_rows), "ipv4_dns_candidates": len(dns_rows),
            "new_by_service": {name: int(frame.loc[new, "Dst Port"].eq(port).sum()) for port, name in PORT_LABELS.items()}}
