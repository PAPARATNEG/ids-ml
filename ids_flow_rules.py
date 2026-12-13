"""Вычислить потоковые признаки горизонтального сканирования и продолжительных загрузок."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cic_traffic_history import earlier_counts
from cicids_context import field_hash, previous_distinct
from ids_botnet_context import Branch

FEATURES = {
    "scan": ("service_destinations_prior_120s",),
    "upload": ("outbound_only_payload", "uploads_prior_900s"),
}


def completion_times(frame):
    starts = pd.to_datetime(frame.Timestamp, format="mixed", errors="coerce")
    duration = pd.to_numeric(frame["Flow Duration"], errors="coerce")
    endpoints = frame[["Src IP", "Dst IP"]].astype("string").fillna("")
    valid = starts.notna() & duration.between(0, 1e15) & endpoints.ne("").all(axis=1)
    elapsed = duration.where(valid, 0).round().to_numpy(dtype=np.int64)
    return starts.to_numpy(dtype="datetime64[us]").view(np.int64) + elapsed, valid.to_numpy(dtype=bool)


def scan(frame, completed, valid):
    columns = ["Protocol", "Dst Port", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
               "Total Length of Bwd Packet", "SYN Flag Count"]
    protocol, port, packets_out, packets_back, bytes_out, bytes_back, syn = (
        frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T)
    # Экспортёр может объединять повторные отправки одного и того же SYN без ответа.
    selected = (valid & (protocol == 6) & (port > 0) & (port <= 65535) & (port == np.floor(port))
                & (packets_out >= 1) & (syn == packets_out) & (packets_back == 0)
                & (bytes_out == 0) & (bytes_back == 0))
    rows = np.flatnonzero(selected)
    part = frame.iloc[rows]
    source_service = field_hash(part, ("Src IP", "Dst Port"))
    destination = field_hash(part, ("Dst IP",))
    values = previous_distinct(completed[rows], source_service, destination, (120_000_000,))
    return Branch(rows, values)


def upload(frame, completed, valid, persistent):
    rows = np.flatnonzero(valid & persistent)
    part = frame.iloc[rows]
    pair = field_hash(part, ("Src IP", "Dst IP", "Dst Port"))
    prior = earlier_counts(completed[rows], pair, np.arange(len(rows)), (900_000_000,))[:, 0]
    outbound_only = pd.to_numeric(part["Total Length of Bwd Packet"], errors="coerce").eq(0)
    return Branch(rows, np.column_stack((outbound_only, prior)).astype(np.float32))
