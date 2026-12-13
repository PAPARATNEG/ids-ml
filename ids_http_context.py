"""Вычислить историю для завершённых TCP-потоков веб-сервиса."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cic_traffic_history import earlier_counts
from cic_web_burst import WEB_PORTS

WINDOWS = (5, 30, 60, 120)
FLOW_FIELDS = ("Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
               "Total Length of Bwd Packet", "SYN Flag Count", "RST Flag Count", "FIN Flag Count")
INPUT_COLUMNS = ("Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Timestamp", *FLOW_FIELDS)
GROUPS = ("server", "pair", "server_shape", "pair_shape")
FEATURES = (
    "duration_us", "client_packets", "server_packets", "client_bytes", "server_bytes", "syn", "rst", "fin",
    *[f"{group}_prior_{window}s" for group in GROUPS for window in WINDOWS],
    *[f"server_shape_share_{window}s" for window in WINDOWS],
)


@dataclass
class WebFlows:
    rows: np.ndarray
    completed_us: np.ndarray
    features: np.ndarray
    input_rows: int


def build(frame: pd.DataFrame) -> WebFlows:
    """Привести обратные потоки к тому же направлению относительно сервиса перед расчётом истории."""
    columns = ["Src Port", "Dst Port", "Protocol", *FLOW_FIELDS]
    numbers = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    source_port, destination_port, protocol = numbers[:, :3].T
    source_web = np.isin(source_port, WEB_PORTS)
    destination_web = np.isin(destination_port, WEB_PORTS)
    reverse = source_web & ~destination_web
    parsed = pd.to_datetime(frame["Timestamp"], format="mixed", errors="coerce")
    endpoints = frame[["Src IP", "Dst IP"]].astype("string").fillna("")
    endpoints = endpoints.apply(lambda value: value.str.strip())
    finite = (np.isfinite(numbers) & (numbers >= 0) & (numbers <= 1e15)).all(axis=1)
    valid_ports = ((source_port <= 65535) & (destination_port <= 65535)
                   & (source_port == np.floor(source_port)) & (destination_port == np.floor(destination_port)))
    rows = np.flatnonzero(finite & valid_ports & (protocol == 6) & (source_web | destination_web)
                          & parsed.notna().to_numpy() & endpoints.ne("").all(axis=1).to_numpy())
    if not len(rows):
        return WebFlows(rows, np.empty(0, dtype=np.int64), np.empty((0, len(FEATURES)), dtype=np.float32), len(frame))

    raw = numbers[rows, 3:]
    starts = parsed.to_numpy(dtype="datetime64[us]").view(np.int64)[rows]
    completed = starts + np.rint(raw[:, 0]).astype(np.int64)
    orientation = reverse[rows]
    src, dst = endpoints.to_numpy()[rows].T
    clients = np.where(orientation, dst, src)
    servers = np.where(orientation, src, dst)
    services = np.where(orientation, source_port[rows], destination_port[rows]).astype(np.int64)
    raw[:, 1:3] = np.where(orientation[:, None], raw[:, [2, 1]], raw[:, 1:3])
    raw[:, 3:5] = np.where(orientation[:, None], raw[:, [4, 3]], raw[:, 3:5])

    packet_bin = np.floor(np.log2(1 + raw[:, 1] + raw[:, 2])).astype(np.int64)
    byte_bin = np.floor(np.log2(1 + raw[:, 3] + raw[:, 4])).astype(np.int64)
    keys = pd.DataFrame({"client": clients, "server": servers, "service": services,
                         "shape": (packet_bin << 6) | byte_bin})
    fields = (("server", "service"), ("client", "server", "service"),
              ("server", "service", "shape"), ("client", "server", "service", "shape"))
    query = np.arange(len(rows))
    seconds = completed // 1_000_000
    histories = [earlier_counts(seconds, pd.util.hash_pandas_object(keys[list(field)], index=False).to_numpy(),
                                query, WINDOWS) for field in fields]
    shares = histories[2] / np.maximum(histories[0], 1)
    values = np.column_stack((raw, *histories, shares)).astype(np.float32)
    return WebFlows(rows, completed, values, len(frame))


def read(path: Path) -> WebFlows:
    frame = pd.read_csv(path, usecols=INPUT_COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    return build(frame)
