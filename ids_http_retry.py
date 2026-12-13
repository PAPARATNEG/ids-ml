"""Подсчитать предыдущие TCP-потоки без ответа для того же клиента и веб-сервиса."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cic_traffic_history import earlier_counts
from ids_http_context import FEATURES, WEB_PORTS, WebFlows

ENDPOINT_FIELDS = ("Src IP", "Dst IP", "Src Port", "Dst Port")
WINDOW_SECONDS = 30


def scores(frame: pd.DataFrame, observed: WebFlows) -> np.ndarray:
    if len(frame) != observed.input_rows:
        raise ValueError("Endpoint rows do not align with web history")
    unanswered = observed.features[:, FEATURES.index("server_packets")] == 0
    rows = observed.rows[unanswered]
    result = np.full(observed.input_rows, -np.inf)
    if not len(rows):
        return result
    part = frame.iloc[rows]
    src, dst = part[["Src IP", "Dst IP"]].astype("string").apply(lambda value: value.str.strip()).to_numpy().T
    source_port = pd.to_numeric(part["Src Port"], errors="raise").to_numpy(dtype=np.int64)
    destination_port = pd.to_numeric(part["Dst Port"], errors="raise").to_numpy(dtype=np.int64)
    reverse = np.isin(source_port, WEB_PORTS) & ~np.isin(destination_port, WEB_PORTS)
    keys = pd.DataFrame({"client": np.where(reverse, dst, src), "server": np.where(reverse, src, dst),
                         "service": np.where(reverse, source_port, destination_port)})
    pair = pd.util.hash_pandas_object(keys, index=False).to_numpy()
    seconds = observed.completed_us[unanswered] // 1_000_000
    result[rows] = earlier_counts(seconds, pair, np.arange(len(rows)), (WINDOW_SECONDS,))[:, 0]
    return result


def read(path: Path, observed: WebFlows) -> np.ndarray:
    frame = pd.read_csv(path, usecols=ENDPOINT_FIELDS, low_memory=False,
                        dtype=dict.fromkeys(("Src IP", "Dst IP"), "string"))
    return scores(frame, observed)
