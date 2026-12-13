"""Вычислить признаки по прошлым потокам Telnet и TCP с преобладанием ACK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cic_traffic_history import earlier_counts
from cicids_context import previous_distinct

WINDOWS = (5, 30, 120)
TELNET_PORTS = (23, 2323)
FLOW_FIELDS = ("Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
               "Total Length of Bwd Packet", "SYN Flag Count", "ACK Flag Count", "RST Flag Count",
               "FIN Flag Count", "PSH Flag Count")
INPUT_COLUMNS = ("Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Timestamp", *FLOW_FIELDS)
GROUPS = {
    "telnet": ("pair", "client", "server", "client_shape"),
    "ack": ("pair", "sender", "receiver", "pair_shape"),
}
FEATURES = {
    name: (*FLOW_FIELDS, *[f"{group}_prior_{window}s" for group in groups for window in WINDOWS],
           *[f"{'destinations' if name == 'telnet' else 'destination_ports'}_prior_{window}s" for window in WINDOWS])
    for name, groups in GROUPS.items()
}


@dataclass(frozen=True)
class Branch:
    rows: np.ndarray
    features: np.ndarray


def counts_by_group(seconds, data, keys):
    hashes = [pd.util.hash_pandas_object(data[list(columns)], index=False).to_numpy() for columns in keys]
    query = np.arange(len(seconds))
    return [earlier_counts(seconds, key, query, WINDOWS) for key in hashes]


def telnet_features(raw, seconds, src, dst, sport, dport):
    reverse = np.isin(sport, TELNET_PORTS) & ~np.isin(dport, TELNET_PORTS)
    client, server = np.where(reverse, dst, src), np.where(reverse, src, dst)
    service = np.where(reverse, sport, dport)
    raw[:, 1:3] = np.where(reverse[:, None], raw[:, [2, 1]], raw[:, 1:3])
    raw[:, 3:5] = np.where(reverse[:, None], raw[:, [4, 3]], raw[:, 3:5])
    packet_bin = np.floor(np.log2(1 + raw[:, 1] + raw[:, 2])).astype(np.int64)
    byte_bin = np.floor(np.log2(1 + raw[:, 3] + raw[:, 4])).astype(np.int64)
    identities = pd.DataFrame({"client": client, "server": server, "service": service,
                               "shape": (packet_bin << 6) | byte_bin})
    keys = (("client", "server", "service"), ("client",), ("server", "service"), ("client", "service", "shape"))
    prior = counts_by_group(seconds, identities, keys)
    client_key = pd.util.hash_pandas_object(identities[["client"]], index=False).to_numpy()
    server_key = pd.util.hash_pandas_object(identities[["server"]], index=False).to_numpy()
    destinations = previous_distinct(seconds, client_key, server_key, WINDOWS)
    return np.column_stack((raw, *prior, destinations)).astype(np.float32)


def ack_features(raw, seconds, src, dst, _sport, dport):
    packet_bin = np.floor(np.log2(1 + raw[:, 1] + raw[:, 2])).astype(np.int64)
    byte_bin = np.floor(np.log2(1 + raw[:, 3] + raw[:, 4])).astype(np.int64)
    identities = pd.DataFrame({"src": src, "dst": dst, "shape": (packet_bin << 6) | byte_bin})
    keys = (("src", "dst"), ("src",), ("dst",), ("src", "dst", "shape"))
    prior = counts_by_group(seconds, identities, keys)
    pair = pd.util.hash_pandas_object(identities[["src", "dst"]], index=False).to_numpy()
    ports = previous_distinct(seconds, pair, dport, WINDOWS)
    return np.column_stack((raw, *prior, ports)).astype(np.float32)


def build(frame: pd.DataFrame) -> dict[str, Branch]:
    fields = ["Src Port", "Dst Port", "Protocol", *FLOW_FIELDS]
    numeric = frame[fields].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    sport, dport, protocol = numeric[:, :3].T
    raw = numeric[:, 3:]
    parsed = pd.to_datetime(frame.Timestamp, format="mixed", errors="coerce")
    endpoints = frame[["Src IP", "Dst IP"]].astype("string").fillna("").apply(lambda value: value.str.strip())
    src, dst = endpoints.to_numpy().T
    usable = ((np.isfinite(numeric) & (numeric >= 0) & (numeric <= 1e15)).all(axis=1)
              & (protocol == 6) & parsed.notna().to_numpy() & endpoints.ne("").all(axis=1).to_numpy()
              & (sport <= 65535) & (dport <= 65535) & (sport == np.floor(sport)) & (dport == np.floor(dport)))
    telnet = usable & (np.isin(sport, TELNET_PORTS) | np.isin(dport, TELNET_PORTS))
    ack = usable & (numeric[:, fields.index("ACK Flag Count")] > 0) & (numeric[:, fields.index("SYN Flag Count")] == 0)
    ack &= numeric[:, fields.index("FIN Flag Count")] == 0
    starts = parsed.to_numpy(dtype="datetime64[us]").view(np.int64)
    result = {}
    for name, eligible, builder in (("telnet", telnet, telnet_features), ("ack", ack, ack_features)):
        rows = np.flatnonzero(eligible)
        if not len(rows):
            result[name] = Branch(rows, np.empty((0, len(FEATURES[name])), dtype=np.float32))
            continue
        seconds = (starts[rows] + np.rint(raw[rows, 0]).astype(np.int64)) // 1_000_000
        values = builder(raw[rows], seconds, src[rows], dst[rows], sport[rows].astype(np.int64), dport[rows].astype(np.int64))
        result[name] = Branch(rows, values)
    return result


def read(path: Path) -> dict[str, Branch]:
    frame = pd.read_csv(path, usecols=INPUT_COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    return build(frame)
