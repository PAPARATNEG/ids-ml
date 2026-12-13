"""Построить признаки истории завершённых потоков CICIDS2017 в порядке строк CSV."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cic_cross_dataset import CORE_2017
from cic_traffic_history import earlier_counts
from cic_web_burst import WEB_PORTS, shape_keys

WINDOWS = (5, 30, 60, 120)
SCAN_WINDOWS = (5, 30, 60)
WEB_WINDOW = 60
WEB_MIN_COUNT = 720
SCAN_PAIR_WINDOW = 30
SCAN_PAIR_MIN_PORTS = 100
SCAN_SOURCE_WINDOW = 60
SCAN_SOURCE_MIN_PORTS = 240
GROUPS = ("source", "pair", "service", "shape")
PORT_GROUPS = {21: 1, 22: 2, 25: 3, 53: 4, 80: 5, 443: 6, 8000: 5, 8080: 5, 8443: 6,
               110: 7, 143: 7, 993: 7, 995: 7, 123: 8, 139: 9, 445: 9, 3389: 10}
FEATURES = ("service_group", *[f"{name}_prior_{window}s" for name in GROUPS for window in WINDOWS],
            *[f"source_distinct_hosts_{window}s" for window in SCAN_WINDOWS],
            *[f"pair_small_flow_distinct_ports_{window}s" for window in SCAN_WINDOWS],
            "source_small_flow_distinct_ports_60s")
TIME_NA = np.datetime64("NaT", "us").view(np.int64)
RATE_FIELDS = ("Flow Bytes/s", "Flow Packets/s")
TCP_LIFETIME = "Total TCP Flow Time"
INPUT_COLUMNS = (*CORE_2017, *RATE_FIELDS, TCP_LIFETIME, "Src IP", "Dst IP", "Dst Port", "Timestamp")


@dataclass
class Context:
    x: np.ndarray
    completed_us: np.ndarray
    web_history: np.ndarray
    scan_history: np.ndarray
    source_scan_history: np.ndarray
    large_response: np.ndarray
    persistent_upload: np.ndarray


def previous_distinct(seconds, groups, values, windows):
    """Подсчитать разные значения в интервале [completion-window, completion) для каждой группы."""
    result = np.zeros((len(seconds), len(windows)), dtype=np.float32)
    if not len(seconds):
        return result
    order = np.lexsort((seconds, groups))
    ordered_group, ordered_time, ordered_values = groups[order], seconds[order], values[order]
    boundaries = np.r_[0, np.flatnonzero(ordered_group[1:] != ordered_group[:-1]) + 1, len(order)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi - lo < 2:
            continue
        times, keys = ordered_time[lo:hi], ordered_values[lo:hi]
        queries, ends, inverse = np.unique(times, return_index=True, return_inverse=True)
        for column, window in enumerate(windows):
            starts = np.searchsorted(times, queries - window)
            active = {}
            left = right = 0
            sums = np.empty(len(queries), dtype=np.float32)
            for i, (start, end) in enumerate(zip(starts, ends)):
                while right < end:
                    key = keys[right]
                    active[key] = active.get(key, 0) + 1
                    right += 1
                while left < start:
                    key = keys[left]
                    active[key] -= 1
                    if active[key] == 0:
                        del active[key]
                    left += 1
                sums[i] = len(active)
            result[order[lo:hi], column] = sums[inverse]
    return result


def field_hash(frame, fields):
    return pd.util.hash_pandas_object(frame[list(fields)], index=False).to_numpy(dtype=np.uint64)


def tcp_anomalies(raw, port, lifetime):
    protocol, duration, packets_out, packets_back, bytes_out, bytes_back = raw.T
    eligible = (protocol == 6) & (duration >= 20_000_000) & (bytes_out > 0) & np.isfinite(raw).all(axis=1)
    large_response = (eligible & (bytes_back >= 1_000_000) & (bytes_back >= bytes_out * 400)
                      & (bytes_back >= duration * 0.05) & (packets_out >= packets_back * 1.2))
    unclassified_service = (port > 0) & (port <= 65535) & ~np.isin(port, tuple(PORT_GROUPS))
    persistent_upload = (eligible & unclassified_service & (lifetime >= 60_000_000) & (bytes_out >= 2000)
                         & (bytes_out >= np.maximum(1, bytes_back) * 20) & (packets_back >= packets_out * 0.5))
    return large_response, persistent_upload


def extract(frame):
    """Использовать нормализованные конечные точки как ключи группировки истории."""
    numbers = frame[[*CORE_2017, *RATE_FIELDS, TCP_LIFETIME, "Dst Port"]].apply(pd.to_numeric, errors="coerce")
    raw = numbers[list(CORE_2017)].to_numpy(dtype=np.float64)
    rates = numbers[list(RATE_FIELDS)].to_numpy(dtype=np.float64)
    ports = numbers["Dst Port"].to_numpy(dtype=np.float64)
    large_response, persistent_upload = tcp_anomalies(raw, ports, numbers[TCP_LIFETIME].to_numpy(dtype=np.float64))
    timestamp = pd.to_datetime(frame["Timestamp"], format="mixed", errors="coerce")
    valid_time = (timestamp.notna().to_numpy() & np.isfinite(raw).all(axis=1) & (raw >= 0).all(axis=1)
                  & (raw <= 1e15).all(axis=1) & (raw[:, 0] <= 255) & np.isfinite(rates).all(axis=1))
    completed = np.full(len(frame), TIME_NA, dtype=np.int64)
    starts = timestamp.to_numpy(dtype="datetime64[us]").view(np.int64)
    completed[valid_time] = starts[valid_time] + np.rint(raw[valid_time, 1]).astype(np.int64)
    endpoints = frame[["Src IP", "Dst IP"]].astype("string").fillna("")
    for name in endpoints:
        endpoints[name] = endpoints[name].str.strip()
    valid_port = (ports >= 0) & (ports <= 65535) & (ports == np.floor(ports))
    rows = np.flatnonzero(valid_time & valid_port & endpoints.ne("").all(axis=1).to_numpy())
    x = np.zeros((len(frame), len(FEATURES)), dtype=np.float32)
    web_history = np.zeros(len(frame), dtype=np.float32)
    scan_history = np.zeros((len(frame), len(SCAN_WINDOWS)), dtype=np.float32)
    source_scan_history = np.zeros(len(frame), dtype=np.float32)
    if not len(rows):
        return Context(x, completed, web_history, scan_history, source_scan_history, large_response, persistent_upload)
    values, port, keys = raw[rows], ports[rows].astype(np.int64), endpoints.iloc[rows].copy()
    keys["Dst Port"] = port
    keys["Protocol"] = values[:, 0].astype(np.int64)
    source = field_hash(keys, ("Src IP",))
    destination = field_hash(keys, ("Dst IP",))
    pair = field_hash(keys, ("Src IP", "Dst IP"))
    service = field_hash(keys, ("Src IP", "Dst IP", "Protocol", "Dst Port"))
    _, _, shape = shape_keys(keys, values, port)
    # Учитываем форму потоков отдельно для каждого транспортного протокола, даже при совпадении пары и порта.
    shape = np.where(values[:, 0] == 6, shape, shape ^ (keys["Protocol"].to_numpy(dtype=np.uint64) << 48))
    seconds = completed[rows] // 1_000_000
    query = np.arange(len(rows))
    histories = [earlier_counts(seconds, key, query, WINDOWS) for key in (source, pair, service, shape)]
    host_fanout = previous_distinct(seconds, source, destination, SCAN_WINDOWS)

    packet_count = values[:, 2] + values[:, 3]
    payload = values[:, 4] + values[:, 5]
    small = np.flatnonzero(np.isin(values[:, 0], (6, 17)) & (port > 0) & (packet_count <= 6) & (payload == 0))
    small_history = np.zeros((len(rows), len(SCAN_WINDOWS)), dtype=np.float32)
    small_history[small] = previous_distinct(seconds[small], pair[small], port[small], SCAN_WINDOWS)
    scan_history[rows] = small_history
    source_scan_history[rows[small]] = previous_distinct(seconds[small], source[small], port[small], (SCAN_SOURCE_WINDOW,))[:, 0]
    web = (values[:, 0] == 6) & np.isin(port, WEB_PORTS)
    web_history[rows[web]] = histories[-1][web, WINDOWS.index(WEB_WINDOW)]
    service_group = pd.Series(port).map(PORT_GROUPS).fillna(0).to_numpy(dtype=np.float32)
    x[rows] = np.column_stack((service_group, *histories, host_fanout, small_history, source_scan_history[rows]))
    return Context(x, completed, web_history, scan_history, source_scan_history, large_response, persistent_upload)


def read_context(path):
    frame = pd.read_csv(path, usecols=INPUT_COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    return extract(frame)


def scan_alerts(context):
    pair = context.scan_history[:, SCAN_WINDOWS.index(SCAN_PAIR_WINDOW)]
    return (pair >= SCAN_PAIR_MIN_PORTS) | (context.source_scan_history >= SCAN_SOURCE_MIN_PORTS)
