"""Применить сохранённую IDS к недавно завершённым потокам с учётом доступной истории."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

import audit_sql_followup as web_followup
import cicids_context as history
import ids_botnet_context as botnet
import ids_flow_rules as flow_rules
import ids_http_context as web
import ids_http_response as http_response
import ids_http_retry as http_retry
import ids_iot_context as iot
import ids_scan_followup as scan_followup
import train_ids_iot as iot_policy
from audit_ids_http import load_policy
from cicids_all_days import model_matrix
from ids_scan_followup import ENDPOINTS
from run_ids import IDS_PATHS, PROJECT, RunError
from train_ids_botnet import Capture, alerts, branch_alerts, load_saved_botnet, scores_for
from train_ids_http import Observed, web_scores
from train_models import probabilities, read_json, sha256


UPLOAD_HISTORY_SECONDS = 900
MICROS_PER_SECOND = 1_000_000


@dataclass(frozen=True)
class Decisions:
    available: np.ndarray
    detectors: dict[str, np.ndarray]


def new_branch(branch: botnet.Branch, offset: int) -> botnet.Branch:
    selected = branch.rows >= offset
    return botnet.Branch(branch.rows[selected] - offset, branch.features[selected])


class GeneralIDS:
    """Оценить потоки общей моделью и применить порог рабочей конфигурации."""

    def __init__(self, max_context_rows: int):
        path = PROJECT / IDS_PATHS["base-model"]
        adapted = read_json(path.with_name("manifest.json"))
        coverage = read_json(PROJECT / IDS_PATHS["coverage-run"] / "manifest.json")
        parent = read_json(PROJECT / IDS_PATHS["botnet-run"] / "manifest.json")
        self.model_sha256 = self.base_model_sha256 = sha256(path)
        self.mode = coverage["selected_historical_mode"]
        self.general_threshold = float(parent["general_threshold"])
        if (adapted["status"] != "completed" or adapted["model_sha256"] != self.base_model_sha256
                or coverage["status"] != "completed" or coverage["context_sha256"] != sha256(history.__file__)
                or not self.mode.startswith("hybrid_ml_") or not 0 <= self.general_threshold <= 1
                or parent["http_policy_sha256"] != sha256(PROJECT / IDS_PATHS["policy"])):
            raise ValueError("The general model or its cutoff differs from the frozen policy")
        self.bundle = joblib.load(path)
        self.columns = set(self.bundle["flow_columns"]).union(history.INPUT_COLUMNS, ENDPOINTS)
        self.initialize_history(max_context_rows, max(history.WINDOWS))

    def initialize_history(self, max_context_rows, history_seconds):
        self.max_context_rows = max_context_rows
        self.history_seconds = history_seconds
        self.frame = pd.DataFrame()
        self.base_available = np.empty(0, dtype=bool)
        self.anchors = np.empty(0, dtype=bool)
        self.completed_us = np.empty(0, dtype=np.int64)

    def context_frame(self, incoming):
        offset = len(self.frame)
        if offset + len(incoming) > self.max_context_rows:
            raise RunError(f"Контекст IDS превысил лимит {self.max_context_rows:,} потоков.")
        return pd.concat((self.frame, incoming), ignore_index=True) if offset else incoming.reset_index(drop=True)

    def retain_history(self, through_us: int | None, idle_seconds: int):
        if through_us is None or not idle_seconds:
            return
        # Сохраняем потоки, которые ещё могут повлиять на решение, с учётом тайм-аута простоя.
        cutoff = (through_us // MICROS_PER_SECOND - idle_seconds - self.history_seconds) * MICROS_PER_SECOND
        keep = self.completed_us >= cutoff
        if not keep.all():
            self.frame = self.frame.loc[keep].reset_index(drop=True)
            self.base_available = self.base_available[keep]
            self.anchors = self.anchors[keep]
            self.completed_us = self.completed_us[keep]

    def classify(self, incoming: pd.DataFrame) -> Decisions:
        offset = len(self.frame)
        frame = self.context_frame(incoming)
        scores, available = self.general_scores(incoming, history.extract(frame).x[offset:])
        general = scores >= self.general_threshold
        completed, valid = flow_rules.completion_times(frame)
        self.frame = frame
        self.base_available = np.r_[self.base_available, available]
        self.anchors = np.r_[self.anchors, general]
        self.completed_us = np.where(valid, completed, history.TIME_NA)
        return Decisions(available, {"general": general})

    def general_scores(self, incoming, context):
        flow_columns = self.bundle["flow_columns"]
        features, available = model_matrix(incoming, flow_columns)
        scores = np.full(len(incoming), -np.inf)
        if self.mode.startswith("hybrid_ml_") and len(features):
            budget = self.mode.removeprefix("hybrid_ml_")
            use_context = len(self.bundle["feature_columns"]) != len(flow_columns)
            values = np.column_stack((features, context[available])) if use_context else features
            scored = probabilities(self.bundle["pipeline"], values)
            selected = scored >= self.bundle["thresholds"][budget]
            scores[np.flatnonzero(available)[selected]] = scored[selected]
        return scores, available


class LiveIDS(GeneralIDS):
    def __init__(self, modbus_clients: Path | None, max_context_rows: int, *, vertical_scan: bool = False):
        args = SimpleNamespace(**{key.replace("-", "_"): PROJECT / value for key, value in IDS_PATHS.items()})
        self.detector, self.variant, self.bundle, self.mode, _, self.retry, _ = load_policy(args)
        self.parent, prior = load_saved_botnet(args.botnet_run, args.policy)
        followup = read_json(args.web_followup)
        self.window = int(followup["window_seconds"])
        if (followup["parent_policy_sha256"] != prior["model_sha256"] or self.window < 1
                or self.parent.get("general_threshold") is None or not self.parent.get("confirm_http_responses")):
            raise ValueError("The web follow-up policy requires the matching saved IDS")
        artifact = args.reuse / iot_policy.MODEL_FILE
        manifest = read_json(args.reuse / "manifest.json")
        fingerprints = {"parent": prior["model_sha256"], "web_policy": sha256(args.web_followup),
                        "web_context": sha256(web_followup.__file__), "iot_context": sha256(iot.__file__),
                        "policy_code": sha256(iot_policy.__file__)}
        self.model_sha256 = sha256(artifact)
        if fingerprints != manifest["dependencies"] or self.model_sha256 != manifest["model_sha256"]:
            raise ValueError("The saved IoT candidate differs from the frozen manifest")
        self.choices = joblib.load(artifact)
        self.authorized = iot_policy.load_modbus_clients(modbus_clients)
        self.columns = set(self.bundle["flow_columns"]).union(history.INPUT_COLUMNS, iot.COLUMNS, web.INPUT_COLUMNS)
        self.vertical_scan = vertical_scan
        if vertical_scan:
            self.columns.update(scan_followup.COLUMNS)
        self.base_model_sha256 = sha256(args.base_model)
        self.general_threshold = self.parent["general_threshold"]
        self.initialize_history(max_context_rows, max(UPLOAD_HISTORY_SECONDS, self.window, max(web.WINDOWS),
                                                      max(botnet.WINDOWS), max(history.WINDOWS), http_retry.WINDOW_SECONDS))

    def classify(self, incoming: pd.DataFrame) -> Decisions:
        offset, count = len(self.frame), len(incoming)
        frame = self.context_frame(incoming)
        network = history.extract(frame)
        general_scores, base_available = self.general_scores(frame.iloc[offset:], network.x[offset:])
        all_base_available = np.r_[self.base_available, base_available]
        general = general_scores >= self.parent["general_threshold"]
        all_anchors = np.r_[self.anchors, general]

        web_history = web.build(frame)
        selected = web_history.rows >= offset
        observed_web = web.WebFlows(web_history.rows[selected] - offset, web_history.completed_us[selected],
                                    web_history.features[selected], count)
        rule_flags = self.network_rules(network, offset, base_available)
        rules = np.logical_or.reduce(list(rule_flags.values()))
        available = base_available.copy()
        available[observed_web.rows] = True
        observed = Observed(observed_web, np.full(count, "", dtype=object), np.zeros(count, dtype=bool),
                            np.zeros(count, dtype=np.int8), np.empty(0, dtype="datetime64[D]"),
                            base_available, available, rules, general_scores, rule_flags)

        models = self.detector["models"]
        chosen = {self.variant: models[self.variant]} if self.variant in models else {}
        http = web_scores(observed, chosen)[self.variant] >= self.detector["thresholds"][self.variant]
        retries = np.zeros(count, dtype=bool)
        if self.retry:
            retries = http_retry.scores(frame, web_history)[offset:] >= self.retry["threshold"]
        previous = rules | (general_scores >= self.detector["general_threshold"]) | http | retries
        http[observed_web.rows] &= ~http_response.needs_confirmation(observed_web)
        core = http | retries
        for name, flags in rule_flags.items():
            if name not in self.parent.get("advisory_rules", ()):
                core |= flags

        branches = botnet.build(frame)
        completed, valid = flow_rules.completion_times(frame)
        settings = self.parent["settings"]
        if "scan" in settings:
            branches["scan"] = flow_rules.scan(frame, completed, valid)
        if "upload" in settings:
            branches["upload"] = flow_rules.upload(frame, completed, valid,
                                                   network.persistent_upload & all_base_available)
        branches = {name: new_branch(branch, offset) for name, branch in branches.items()}
        for branch in branches.values():
            available[branch.rows] = True
        capture = Capture(observed, previous, core, branches, scores_for(branches, self.parent["models"], count))
        fixed = {"core": core.copy(), **{name: branch_alerts(capture, name, profiles)
                                        for name, profiles in settings.items()}}
        followup = web_followup.followup_rows(frame, web_history, all_anchors, self.window)
        fixed["web_followup"] = np.zeros(count, dtype=bool)
        fixed["web_followup"][followup[followup >= offset] - offset] = True
        if "ack" in fixed:
            ack = branches["ack"]
            duration, sent, received = ack.features[:, [botnet.FLOW_FIELDS.index(name) for name in (
                "Flow Duration", "Total Length of Fwd Packet", "Total Length of Bwd Packet")]].T
            data_session = (duration > 10_000_000) & (sent > 0) & (received > 0) & (sent + received >= 65_536)
            fixed["ack"][ack.rows[data_session]] = False

        services = {name: new_branch(branch, offset) for name, branch in iot.build(frame).items()}
        for branch in services.values():
            available[branch.rows] = True
        clients = iot.unapproved_modbus_clients(incoming, services["modbus"], self.authorized)
        trial = iot_policy.Trial(observed, alerts(capture, settings, self.parent["general_threshold"]),
                                 general, fixed, services, clients)
        masks = iot_policy.decision_masks(trial, self.choices)
        if self.vertical_scan:
            vertical = scan_followup.detect(frame, completed, valid)[offset:]
            available |= vertical
            masks[scan_followup.DETECTOR] = vertical

        self.frame = frame
        self.base_available = all_base_available
        self.anchors = all_anchors
        self.completed_us = np.where(valid, completed, history.TIME_NA)
        return Decisions(available, masks)

    def network_rules(self, network, offset, available):
        flags = {"web_burst": available & (network.web_history[offset:] >= history.WEB_MIN_COUNT)}
        if self.mode != "web_60s":
            flags["portscan"] = available & history.scan_alerts(network)[offset:]
        if self.mode == "network_rules" or self.mode.startswith("hybrid_ml_"):
            flags.update(large_response=available & network.large_response[offset:],
                         persistent_upload=available & network.persistent_upload[offset:])
        return flags
