"""Отмечать необычные серии повторов DNS поверх IPv6 в сохранённых захватах."""

from collections import Counter, defaultdict, deque
from decimal import Decimal
import hashlib
from ipaddress import ip_address
import subprocess

import pandas as pd


DETECTOR = "ipv6_dns_repetition"
WINDOW_SECONDS = 300
MIN_PREVIOUS = 26
FIELDS = ("frame.time_epoch", "ipv6.src", "udp.srcport", "ipv6.dst", "udp.dstport",
          "dns.qry.name", "dns.qry.type", "dns.id")
ENDPOINTS = ("Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol")


def queries(tshark, capture):
    command = [str(tshark), "-n", "-r", str(capture), "-Y",
               "ipv6 && !ip && udp.dstport == 53 && dns.flags.response == 0", "-T", "fields",
               "-E", "occurrence=f"]
    for field in FIELDS:
        command.extend(("-e", field))
    result = subprocess.run(command, check=False, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError(f"TShark не смог разобрать IPv6 DNS в {capture.name}.")
    rows = []
    for line in result.stdout.splitlines():
        cells = line.split("\t")
        if len(cells) != len(FIELDS):
            continue
        stamp, src, sport, dst, dport, name, kind, query_id = cells
        if not (src and sport and dst and dport and name and query_id and kind in ("1", "28")):
            continue
        packet = (ip_address(src).packed, int(sport), ip_address(dst).packed, int(dport),
                  int(Decimal(stamp) * 1_000_000))
        query = hashlib.blake2b(name.casefold().rstrip(".").encode(), digest_size=16).digest()
        rows.append((packet, query, query_id))
    rows.sort(key=lambda row: row[0][-1])
    return rows


def repeated(rows, seconds=WINDOW_SECONDS, minimum=MIN_PREVIOUS):
    active = defaultdict(set)
    expiry = deque()
    span = seconds * 1_000_000
    for packet, name, query_id in rows:
        src, port, dst, _, now = packet
        while expiry and expiry[0][0] < now - span:
            _, old_group, old_transaction = expiry.popleft()
            active[old_group].remove(old_transaction)
            if not active[old_group]:
                del active[old_group]
        group = src, dst, name
        transaction = port, query_id
        seen = active[group]
        if transaction in seen:
            continue
        if len(seen) >= minimum:
            yield packet
        seen.add(transaction)
        expiry.append((now, group, transaction))


def append_alerts(capture, flows, alerts, tshark, eligible):
    observations = queries(tshark, capture)
    flagged = set(repeated(observations))
    if not flagged:
        return {"queries": len(observations), "candidate_queries": 0, "new_alerts": 0}
    frame = pd.read_csv(flows, usecols=ENDPOINTS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    if len(frame) != len(eligible):
        raise ValueError("Invalid flow coverage for IPv6 DNS")
    # Проверяем уникальность во всём CSV, включая строки вне области классификации.
    scope = frame.Protocol.eq(17) & frame["Dst Port"].eq(53) & frame["Src IP"].str.contains(":", regex=False, na=False)
    subset = frame.loc[scope, list(ENDPOINTS)]
    times = pd.to_datetime(subset.Timestamp, format="mixed", errors="coerce", utc=True)
    micros = times.to_numpy(dtype="datetime64[us]").view("int64")
    indices = {}
    counts = Counter()
    for row, stamp in zip(subset.itertuples(index=True, name=None), micros):
        index, _, src, sport, dst, dport, _ = row
        if pd.isna(dst) or pd.isna(sport):
            continue
        key = ip_address(src).packed, int(sport), ip_address(dst).packed, int(dport), int(stamp)
        if key in flagged:
            counts[key] += 1
            indices[key] = index
    previous = pd.read_csv(alerts, keep_default_na=False)
    extra_indices = [indices[key] for key, count in counts.items() if count == 1 and eligible[indices[key]]]
    extra_indices = sorted(set(extra_indices).difference(previous.row_index))
    if extra_indices:
        added = frame.loc[extra_indices].assign(capture=flows.stem, detectors=DETECTOR, row_index=extra_indices)
        merged = pd.concat((previous, added[previous.columns]), ignore_index=True).sort_values("row_index", kind="stable")
        pending = alerts.with_suffix(".dns.tmp")
        try:
            merged.to_csv(pending, index=False)
            pending.replace(alerts)
        finally:
            pending.unlink(missing_ok=True)
    return {"queries": len(observations), "candidate_queries": len(flagged), "new_alerts": len(extra_indices)}
