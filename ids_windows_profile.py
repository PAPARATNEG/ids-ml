"""Добавить оценки проверенного профиля Windows TCP в журнал офлайн-IDS."""

import hashlib

import joblib
import numpy as np
import pandas as pd


DETECTOR = "windows_tcp_profile"
ARTIFACT = "runs/ids_windows_profile_20261211/windows_tcp.joblib"
ENDPOINTS = ("Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol")
BASE_FEATURES = ("Flow Duration", "Packet Length Min", "Packet Length Max", "Packet Length Mean",
                 "Packet Length Std", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
                 "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count")
PAIRS = (("Total Fwd Packet", "Total Bwd packets"),
         ("Total Length of Fwd Packet", "Total Length of Bwd Packet"),
         ("Fwd Packet Length Mean", "Bwd Packet Length Mean"),
         ("Fwd Packet Length Max", "Bwd Packet Length Max"),
         ("Fwd Packet Length Std", "Bwd Packet Length Std"),
         ("Fwd IAT Mean", "Bwd IAT Mean"),
         ("Fwd IAT Std", "Bwd IAT Std"))
INPUT_COLUMNS = frozenset(BASE_FEATURES).union(column for pair in PAIRS for column in pair)


def tcp_features(frame):
    features = frame[list(BASE_FEATURES)].copy()
    for left, right in PAIRS:
        features["min " + left] = frame[[left, right]].min(axis=1, skipna=False)
        features["max " + left] = frame[[left, right]].max(axis=1, skipna=False)
    return np.log1p(features.replace([np.inf, -np.inf], np.nan).where(features.ge(0)))


def tcp_rows(frame):
    # Профиль обучали и проверяли на потоках IPv4 TCP.
    return (frame.Protocol.eq(6) & ~frame["Src IP"].str.contains(":", regex=False, na=True)
            & ~frame["Dst IP"].str.contains(":", regex=False, na=True)).to_numpy(dtype=bool)


def append_alerts(flows, alerts, artifact, eligible):
    frame = pd.read_csv(flows, usecols=INPUT_COLUMNS.union(ENDPOINTS), low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    previous = pd.read_csv(alerts, keep_default_na=False)
    if len(frame) != len(eligible) or previous.row_index.duplicated().any():
        raise ValueError("Invalid flow coverage or alert journal")
    profile = joblib.load(artifact)
    features = tcp_features(frame.loc[tcp_rows(frame) & eligible & ~frame.index.isin(previous.row_index)])
    if features.columns.tolist() != profile["features"]:
        raise ValueError("Windows TCP profile feature schema changed")
    if len(features):
        confidence = profile["model"].predict_proba(features)[:, 1]
        indices = features.index[confidence >= profile["threshold"]]
    else:
        indices = features.index
    if len(indices):
        extra = frame.loc[indices, list(ENDPOINTS)].assign(capture=flows.stem, detectors=DETECTOR,
                                                         row_index=indices)
        merged = pd.concat((previous, extra[previous.columns]), ignore_index=True).sort_values("row_index", kind="stable")
        pending = alerts.with_suffix(".windows.tmp")
        try:
            merged.to_csv(pending, index=False)
            pending.replace(alerts)
        finally:
            pending.unlink(missing_ok=True)
    with artifact.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"new_alerts": len(indices), "evaluated_flows": len(features), "model_sha256": digest}
