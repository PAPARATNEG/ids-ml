"""Вычислить потоковые признаки для пассивного обнаружения MQTT и Modbus на стандартных TCP-портах."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ids_botnet_context import Branch, FLOW_FIELDS, INPUT_COLUMNS, WINDOWS, counts_by_group


SERVICES = {"mqtt": 1883, "modbus": 502}
PACKET_LENGTH_STATS = ("Min", "Max", "Mean", "Std")
DIRECTION_FIELDS = tuple(f"{direction} Packet Length {stat}"
                         for direction in ("Fwd", "Bwd") for stat in PACKET_LENGTH_STATS)
COLUMNS = (*INPUT_COLUMNS, *DIRECTION_FIELDS)
FLOW_FEATURES = ("duration_us", "client_packets", "server_packets", "client_bytes", "server_bytes",
                 *FLOW_FIELDS[5:], *(f"{side}_length_{stat.lower()}" for side in ("client", "server")
                                      for stat in PACKET_LENGTH_STATS),
                 "client_payload_per_packet", "server_payload_per_packet", "client_packet_share")
GROUPS = {"pair": ("client", "server"), "client": ("client",), "server": ("server",),
          "server_shape": ("server", "shape")}
FEATURES = (*FLOW_FEATURES, *(f"{group}_prior_{window}s" for group in GROUPS for window in WINDOWS))


def build(frame: pd.DataFrame) -> dict[str, Branch]:
    ports = frame[["Src Port", "Dst Port", "Protocol"]].apply(pd.to_numeric, errors="coerce")
    sport, dport, proto = ports.to_numpy(dtype=np.float64).T
    port_valid = np.isfinite(sport) & np.isfinite(dport) & (sport == np.floor(sport)) & (dport == np.floor(dport))
    port_valid &= (sport >= 0) & (dport >= 0) & (sport <= 65535) & (dport <= 65535)
    service_src, service_dst = np.isin(sport, list(SERVICES.values())), np.isin(dport, list(SERVICES.values()))
    usable = (proto == 6) & port_valid & (service_src ^ service_dst)
    result = {}
    for service, port in SERVICES.items():
        rows = np.flatnonzero(usable & ((sport == port) | (dport == port)))
        peer = np.where(sport[rows] == port, dport[rows], sport[rows])
        rows = rows[peer >= 1024]
        relevant = frame.iloc[rows]
        raw = relevant[[*FLOW_FIELDS, *DIRECTION_FIELDS]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        parsed = pd.to_datetime(relevant.Timestamp, format="mixed", errors="coerce", utc=True)
        endpoints = relevant[["Src IP", "Dst IP"]].astype("string").fillna("").apply(lambda col: col.str.strip())
        valid = ((np.isfinite(raw) & (raw >= 0) & (raw <= 1e15)).all(axis=1)
                 & parsed.notna().to_numpy() & endpoints.ne("").all(axis=1).to_numpy())
        rows, raw = rows[valid], raw[valid]
        if not len(rows):
            result[service] = Branch(rows, np.empty((0, len(FEATURES)), dtype=np.float32))
            continue

        src, dst = endpoints.to_numpy()[valid].T
        reverse = sport[rows] == port
        client, server = np.where(reverse, dst, src), np.where(reverse, src, dst)
        swapped = [2, 1, 4, 3, *range(14, 18), *range(10, 14)]
        directional = [1, 2, 3, 4, *range(10, 18)]
        raw[np.ix_(reverse, directional)] = raw[np.ix_(reverse, swapped)]
        client_packets, server_packets, client_bytes, server_bytes = raw[:, 1:5].T
        packets = client_packets + server_packets
        packet_bin = np.floor(np.log2(1 + packets)).astype(np.int64)
        byte_bin = np.floor(np.log2(1 + client_bytes + server_bytes)).astype(np.int64)
        identities = pd.DataFrame({"client": client, "server": server, "shape": (packet_bin << 6) | byte_bin})
        starts = parsed.to_numpy(dtype="datetime64[us]").view(np.int64)[valid]
        completed = (starts + np.rint(raw[:, 0]).astype(np.int64)) // 1_000_000
        prior = counts_by_group(completed, identities, GROUPS.values())
        matrix = np.column_stack((raw, client_bytes / np.maximum(1, client_packets),
                                  server_bytes / np.maximum(1, server_packets), client_packets / np.maximum(1, packets),
                                  *prior))
        result[service] = Branch(rows, matrix.astype(np.float32))
    return result


def read(path):
    frame = pd.read_csv(path, usecols=COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    return build(frame)


def unapproved_modbus_clients(endpoints, branch, authorized):
    flags = np.zeros(len(endpoints), dtype=bool)
    if not authorized or not len(branch.rows):
        return flags
    selected = endpoints.iloc[branch.rows]
    reverse = pd.to_numeric(selected["Src Port"], errors="coerce").to_numpy() == SERVICES["modbus"]
    src, dst = selected[["Src IP", "Dst IP"]].astype("string").apply(lambda col: col.str.strip()).to_numpy().T
    client, server = np.where(reverse, dst, src), np.where(reverse, src, dst)
    carries_request = branch.features[:, FEATURES.index("client_bytes")] > 0
    outside_policy = np.fromiter((target in authorized and origin not in authorized[target]
                                  for origin, target in zip(client, server)), dtype=bool, count=len(client))
    flags[branch.rows] = carries_request & outside_policy
    return flags


def asymmetric_mqtt_upload(length, branch):
    flags = np.zeros(length, dtype=bool)
    client, server = branch.features[:, [FEATURES.index("client_bytes"), FEATURES.index("server_bytes")]].T
    flags[branch.rows] = (client >= 1_048_576) & (server <= client / 100)
    return flags
