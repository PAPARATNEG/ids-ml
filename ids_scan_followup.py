"""Обнаружить вертикальное сканирование портов по одиночным TCP-пакетам без ответа."""

import numpy as np
import pandas as pd

from cicids_context import SCAN_PAIR_MIN_PORTS, SCAN_PAIR_WINDOW, field_hash, previous_distinct
from ids_flow_rules import completion_times


DETECTOR = "vertical_scan"
ENDPOINTS = ("Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol")
NUMERIC_COLUMNS = ("Protocol", "Dst Port", "Flow Duration", "Total Fwd Packet", "Total Bwd packets",
                   "Total Length of Fwd Packet", "Total Length of Bwd Packet", "SYN Flag Count", "ACK Flag Count")
COLUMNS = frozenset(ENDPOINTS).union(NUMERIC_COLUMNS)


def detect(frame, completed, valid, *, min_ports=SCAN_PAIR_MIN_PORTS):
    protocol, port, duration, packets_out, packets_back, bytes_out, bytes_back, syn, ack = (
        frame[list(NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T)
    # У потока нулевой длительности скорости пакетов и байтов могут быть неопределены.
    eligible = (valid & (protocol == 6) & (duration == 0) & (packets_out == 1) & (packets_back == 0)
                & (syn == 1) & (ack == 0) & (bytes_out == 0) & (bytes_back == 0)
                & (port > 0) & (port <= 65535) & (port == np.floor(port)))
    rows = np.flatnonzero(eligible)
    pairs = field_hash(frame.iloc[rows], ("Src IP", "Dst IP"))
    prior = previous_distinct(completed[rows], pairs, port[rows].astype(np.uint16), (SCAN_PAIR_WINDOW * 1_000_000,))
    result = np.zeros(len(frame), dtype=bool)
    result[rows] = prior[:, 0] >= min_ports
    return result


def append_alerts(flows, alerts, *, min_ports=SCAN_PAIR_MIN_PORTS):
    """Добавить тревоги детектора в журнал одного захвата по исходным номерам строк."""
    frame = pd.read_csv(flows, usecols=COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    hits = detect(frame, *completion_times(frame), min_ports=min_ports)
    if not hits.any():
        return {"hits": 0, "new_alerts": 0}

    marked = frame.loc[hits, list(ENDPOINTS)].assign(capture=flows.stem, detectors=DETECTOR)
    marked["row_index"] = marked.index
    previous = pd.read_csv(alerts, keep_default_na=False)
    overlap = previous["row_index"].isin(marked.index)
    previous.loc[overlap, "detectors"] = previous.loc[overlap, "detectors"].map(
        lambda names: "|".join(dict.fromkeys((*names.split("|"), DETECTOR))))
    extra = marked.loc[~marked.index.isin(previous["row_index"]), previous.columns]
    merged = pd.concat((previous, extra), ignore_index=True).sort_values("row_index", kind="stable")
    pending = alerts.with_suffix(".tmp")
    merged.to_csv(pending, index=False)
    pending.replace(alerts)
    return {"hits": len(marked), "new_alerts": len(extra)}
