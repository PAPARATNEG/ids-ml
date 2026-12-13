"""Обучить и проверить расширение MQTT и Modbus для сохранённой IDS."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from ipaddress import ip_address
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

import audit_sql_followup as web_followup
import ids_iot_context as iot
from audit_ids_http import load_policy
from cicids_coverage import ATTACK_TARGET, DAILY_LIMIT
from ids_botnet_context import FLOW_FIELDS, Branch
from ids_flow_rules import FEATURES as EXTRA_FAMILIES
from ids_http_retry import ENDPOINT_FIELDS
from preprocess_cicids2017_improved import label_to_binary
from train_ids_botnet import alerts, branch_alerts, goal_status, load_saved_botnet, observe
from train_ids_http import Observed, cutoff, normals_by_day, summarize_rows
from train_models import probabilities, read_json, sha256, write_json


ROLES = ("train", "calibrate", "development", "control", "regression")
PROFILES = ("lightgbm_flow", "lightgbm_history", "random_forest_history")
MODEL_FILE = "iot_detectors.joblib"
SERVICE_CALIBRATION_BUDGET = DAILY_LIMIT / 2
NOVELTY_CALIBRATION_BUDGET = 0.0003


@dataclass
class Trial:
    observed: Observed
    previous: np.ndarray
    general: np.ndarray
    fixed: dict[str, np.ndarray]
    branches: dict[str, Branch]
    modbus_clients: np.ndarray


def learn(paths, sample_cap, jobs, with_novelty=False):
    rng = np.random.default_rng(42)
    samples = {service: [] for service in iot.SERVICES}
    counts = {}
    mqtt_normals = []
    for path in paths:
        frame = pd.read_csv(path, usecols=[*iot.COLUMNS, "Label"], low_memory=False)
        branches = iot.build(frame)
        names, _, excluded, y = label_to_binary(frame.Label, "exclude")
        known = ~excluded & names.ne("NeedManualLabel").fillna(False).to_numpy()
        counts[path.stem] = {}
        for service, branch in branches.items():
            for target in (0, 1):
                eligible = np.flatnonzero(known[branch.rows] & (y[branch.rows] == target))
                if with_novelty and service == "mqtt" and target == 0 and len(eligible):
                    mqtt_normals.append(np.unique(np.round(novelty_features(branch.features[eligible]), 3), axis=0))
                chosen = rng.choice(eligible, min(sample_cap, len(eligible)), replace=False)
                counts[path.stem].setdefault(service, {})[str(target)] = len(chosen)
                if len(chosen):
                    samples[service].append((target, branch.features[chosen]))
    result = {}
    for service, batches in samples.items():
        capture_counts = {target: sum(value == target for value, _ in batches) for target in (0, 1)}
        if not all(capture_counts.values()):
            raise ValueError(f"Need both benign and attack training flows for {service}")
        x = np.concatenate([matrix for _, matrix in batches])
        y = np.concatenate([np.full(len(matrix), target, dtype=np.int8) for target, matrix in batches])
        weights = np.concatenate([np.full(len(matrix), len(y) / (2 * capture_counts[target] * len(matrix)))
                                  for target, matrix in batches])
        models = {
            "lightgbm_flow": lgb.LGBMClassifier(),
            "lightgbm_history": lgb.LGBMClassifier(),
            "random_forest_history": RandomForestClassifier(n_estimators=120, max_depth=12,
                                                             min_samples_leaf=2, random_state=42, n_jobs=jobs),
        }
        result[service] = {}
        for name, model in models.items():
            width = len(iot.FLOW_FEATURES) if name == "lightgbm_flow" else len(iot.FEATURES)
            if name.startswith("lightgbm"):
                model.set_params(n_estimators=120, learning_rate=0.07, num_leaves=15, reg_lambda=2,
                                 min_child_samples=max(2, min(15, int((y == 1).sum()) // 3)),
                                 deterministic=True, force_col_wise=True, n_jobs=jobs, random_state=42, verbosity=-1)
            model.fit(x[:, :width], y, sample_weight=weights)
            result[service][name] = model, width
    return result, counts, mqtt_normals


def assess(path, base, parent, window, chunksize, with_labels=True, authorized=None):
    settings = parent["settings"]
    capture = observe(path, base, parent["models"], chunksize, parent.get("advisory_rules", ()),
                      settings.keys() & EXTRA_FAMILIES.keys(), with_labels, parent["confirm_http_responses"])
    original = alerts(capture, settings, parent["general_threshold"])
    general = capture.observed.general_scores >= parent["general_threshold"]
    fixed = {"core": capture.core.copy(),
             **{name: branch_alerts(capture, name, profiles) for name, profiles in settings.items()}}
    endpoints = pd.read_csv(path, usecols=ENDPOINT_FIELDS, low_memory=False)
    followup = web_followup.followup_rows(endpoints, capture.observed.web, general, window)
    flags = np.zeros_like(general)
    flags[followup] = True
    fixed["web_followup"] = flags
    if "ack" in fixed:
        ack = capture.branches["ack"]
        duration, sent, received = ack.features[:, [FLOW_FIELDS.index(name) for name in (
            "Flow Duration", "Total Length of Fwd Packet", "Total Length of Bwd Packet")]].T
        data_session = (duration > 10_000_000) & (sent > 0) & (received > 0) & (sent + received >= 65_536)
        fixed["ack"][ack.rows[data_session]] = False
    branches = iot.read(path)
    available = capture.observed.available.copy()
    for branch in branches.values():
        available[branch.rows] = True
    clients = iot.unapproved_modbus_clients(endpoints, branches["modbus"], authorized)
    return Trial(replace(capture.observed, available=available), original, general, fixed, branches, clients)


def scores(trial, service, fitted):
    model, width = fitted
    branch = trial.branches[service]
    if not len(branch.rows):
        return np.empty(0, dtype=np.float64)
    return np.asarray(probabilities(model, branch.features[:, :width]), dtype=np.float64)


def novelty_features(features):
    return np.log1p(features[:, :len(iot.FLOW_FEATURES)].astype(np.float64))


def novelty_distances(model, branch):
    if not len(branch.rows):
        return np.empty(0, dtype=np.float64)
    return model.kneighbors(novelty_features(branch.features), return_distance=True)[0][:, 0]


def learn_novelty(normal_parts, calibration, choices, jobs):
    if not normal_parts:
        raise ValueError("MQTT novelty training requires verified benign flows")
    reference = np.unique(np.concatenate(normal_parts), axis=0)
    model = NearestNeighbors(n_neighbors=1, algorithm="kd_tree", n_jobs=jobs).fit(reference)
    threshold = 0.0
    for trial in calibration:
        branch = trial.branches["mqtt"]
        values = novelty_distances(model, branch)
        active = np.logical_or.reduce(list(decision_masks(trial, choices).values()))
        for _, normal in normals_by_day(trial.observed):
            scoped = normal[branch.rows]
            already_alerted = active[branch.rows]
            available = int(normal.sum() * DAILY_LIMIT) - int((normal & active).sum())
            service_limit = int(scoped.sum() * DAILY_LIMIT) - int((scoped & already_alerted).sum())
            allowance = max(0, min(available, service_limit, int(scoped.sum() * NOVELTY_CALIBRATION_BUDGET)))
            threshold = max(threshold, cutoff(values[scoped & ~already_alerted], allowance, 0.0))
    return {"model": model, "threshold": threshold, "reference_shapes": len(reference)}


def decision_masks(trial, choices, use_client_policy=True):
    masks = {**trial.fixed, "general": trial.general.copy()}
    if use_client_policy:
        masks["modbus_client_policy"] = trial.modbus_clients
    if "mqtt" in choices:
        masks["mqtt_upload"] = iot.asymmetric_mqtt_upload(len(trial.general), trial.branches["mqtt"])
        novelty = choices["mqtt"].get("novelty")
        if novelty is not None:
            branch = trial.branches["mqtt"]
            unfamiliar = np.zeros_like(trial.general)
            unfamiliar[branch.rows] = novelty_distances(novelty["model"], branch) >= novelty["threshold"]
            masks["mqtt_novelty"] = unfamiliar
    for service, choice in choices.items():
        rows = trial.branches[service].rows
        masks["general"][rows] = False
        flags = np.zeros_like(trial.general)
        detected = scores(trial, service, choice["fitted"]) >= choice["threshold"]
        if service == "modbus":
            detected &= trial.general[rows]
        flags[rows] = detected
        masks[service] = flags
    return masks


def choose_models(models, calibration, development):
    choices, comparisons = {}, {}
    for service, profiles in models.items():
        comparisons[service] = []
        for name in PROFILES:
            fitted = profiles[name]
            threshold = 0.0
            support = 0
            for trial in calibration:
                rows = trial.branches[service].rows
                score = scores(trial, service, fitted)
                fixed = trial.modbus_clients | np.logical_or.reduce(list(trial.fixed.values()))
                fixed |= iot.asymmetric_mqtt_upload(len(trial.general), trial.branches["mqtt"])
                outside = trial.general.copy()
                for branch in trial.branches.values():
                    outside[branch.rows] = False
                fixed |= outside
                for _, normals in normals_by_day(trial.observed):
                    scoped = normals[rows]
                    support += int(scoped.sum())
                    remaining = int(normals.sum() * DAILY_LIMIT) - int((normals & fixed).sum())
                    allowance = max(0, min(remaining, int(scoped.sum() * SERVICE_CALIBRATION_BUDGET)))
                    threshold = max(threshold, cutoff(score[scoped & ~fixed[rows]], allowance, 0.0))
            if not support:
                raise ValueError(f"No dated benign calibration flows for {service}")
            choice = {"profile": name, "fitted": fitted, "threshold": threshold}
            recalls, false_positive_rates = [], []
            for trial in development:
                rows = trial.branches[service].rows
                observed = trial.observed
                flags = np.logical_or.reduce(list(decision_masks(trial, {service: choice}).values()))[rows]
                for _, normals in normals_by_day(observed):
                    scoped = normals[rows]
                    if scoped.any():
                        false_positive_rates.append(float(flags[scoped].mean()))
                positive = observed.known[rows] & (observed.y[rows] == 1)
                for category in np.unique(observed.labels[rows][positive]):
                    recalls.append(float(flags[positive & (observed.labels[rows] == category)].mean()))
            comparisons[service].append({"choice": choice, "calibration_benign": support,
                                         "min_recall": min(recalls, default=None),
                                         "max_fpr": max(false_positive_rates, default=None)})

        def rank(candidate):
            fpr = candidate["max_fpr"] or 0.0
            recall = candidate["min_recall"] or 0.0
            return fpr <= DAILY_LIMIT, recall, -fpr

        choices[service] = max(comparisons[service], key=rank)["choice"]
    details = {service: [{**{key: value for key, value in item.items() if key != "choice"},
                           "profile": item["choice"]["profile"], "threshold": item["choice"]["threshold"]}
                          for item in candidates] for service, candidates in comparisons.items()}
    return choices, details


def scope_rows(role, path, trial, decisions):
    records = []
    observed = trial.observed
    for service, branch in trial.branches.items():
        rows = branch.rows
        known = observed.known[rows]
        for day in np.unique(observed.dates[rows][known]):
            mask = known & (observed.dates[rows] == day)
            for label in np.unique(observed.labels[rows][mask]):
                selected = rows[mask & (observed.labels[rows] == label)]
                for variant, flags in decisions.items():
                    detected = int(flags[selected].sum())
                    records.append({"role": role, "capture": path.stem, "service": service, "day": str(day),
                                    "category": label, "variant": variant, "rows": len(selected), "alerts": detected,
                                    "rate": detected / len(selected)})
    return records


def reports(output, entries, load, choices, policy_hash):
    summaries, days, categories, scoped = [], [], [], []
    for role, path in entries:
        trial = load(path)
        if not trial.observed.known.any():
            raise ValueError(f"No verified labels in {path.name}")
        base = trial.general | np.logical_or.reduce(list(trial.fixed.values()))
        candidate = np.logical_or.reduce(list(decision_masks(trial, choices).values()))
        decisions = {"saved_ids": trial.previous, "web_and_ack_guard": base, "iot_candidate": candidate}
        if policy_hash is not None:
            decisions["iot_without_client_policy"] = np.logical_or.reduce(list(decision_masks(trial, choices, False).values()))
        a, b, c = summarize_rows(role, path, trial.observed, decisions)
        summaries.extend(a)
        days.extend(b)
        categories.extend(c)
        scoped.extend(scope_rows(role, path, trial, decisions))
        print(f"Audited {role} {path.stem}", flush=True)
    pd.DataFrame(summaries).to_csv(output / "metrics_by_capture.csv", index=False)
    pd.DataFrame(days).to_csv(output / "metrics_by_day.csv", index=False)
    pd.DataFrame(categories).to_csv(output / "metrics_by_type.csv", index=False)
    pd.DataFrame(scoped).to_csv(output / "services_by_day.csv", index=False)
    checked = {"control", "regression", "input"}
    normals = [row for row in days if row["role"] in checked and row["variant"] == "iot_candidate"]
    attacks = [row for row in categories if row["role"] in checked and row["variant"] == "iot_candidate"]
    services = [row for row in scoped if row["role"] in checked and row["variant"] == "iot_candidate"]
    service_benign = [row for row in services if row["category"].upper() == "BENIGN"]
    service_attacks = [row for row in services if row["category"].upper() != "BENIGN"]
    status = goal_status(normals, attacks)
    if any(row["rate"] > DAILY_LIMIT for row in service_benign) or any(row["rate"] < ATTACK_TARGET for row in service_attacks):
        status = "thresholds_exceeded"
    if status == "passed" and ({row["service"] for row in service_attacks} != set(iot.SERVICES)
                               or {row["service"] for row in service_benign} != set(iot.SERVICES)):
        status = "partial_coverage"
    write_json(output / "result.json", {"status": status, "normal_checks": len(normals), "attack_checks": len(attacks),
               "normal_limit": DAILY_LIMIT, "attack_target": ATTACK_TARGET, "service_benign_checks": len(service_benign),
               "service_attack_checks": len(service_attacks), "modbus_clients_sha256": policy_hash})
    print(f"Control result: {status}", flush=True)


def export(output, entries, load, choices):
    tables = []
    columns = ["Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol"]
    for _, path in entries:
        trial = load(path)
        decisions = decision_masks(trial, choices)
        active = trial.observed.available & np.logical_or.reduce(list(decisions.values()))
        data = pd.read_csv(path, usecols=columns, dtype={"Timestamp": "string"}, low_memory=False)
        selected = data.loc[active, columns].assign(capture=path.stem)
        selected["row_index"] = selected.index
        selected["detectors"] = ["|".join(name for name, fired in zip(decisions, row) if fired)
                                 for row in zip(*(flags[active] for flags in decisions.values()))]
        tables.append(selected[["capture", "row_index", *columns, "detectors"]])
    pd.concat(tables, ignore_index=True).to_csv(output / "alerts.csv", index=False)


def load_modbus_clients(path):
    if path is None:
        return {}
    assets = read_json(path)["authorized_clients"]
    if not isinstance(assets, dict) or not assets:
        raise ValueError("The Modbus policy requires an address-to-clients mapping")
    for clients in assets.values():
        if not isinstance(clients, list) or not clients:
            raise ValueError("Each protected Modbus server requires explicit client addresses")
    approved = {str(ip_address(server)): {str(ip_address(client)) for client in clients}
                for server, clients in assets.items()}
    if len(approved) != len(assets):
        raise ValueError("Duplicate protected Modbus server address")
    return approved


def run(args):
    base = load_policy(args)
    parent, prior = load_saved_botnet(args.botnet_run, args.policy)
    policy = read_json(args.web_followup)
    window = int(policy["window_seconds"])
    if (policy["parent_policy_sha256"] != prior["model_sha256"] or window < 1
            or parent.get("general_threshold") is None or not parent.get("confirm_http_responses")):
        raise ValueError("The web follow-up policy requires the matching saved IDS")
    hashes = {"parent": prior["model_sha256"], "web_policy": sha256(args.web_followup),
              "web_context": sha256(web_followup.__file__), "iot_context": sha256(iot.__file__),
              "policy_code": sha256(__file__)}
    policy_hash = sha256(args.modbus_clients) if args.modbus_clients is not None else None
    authorized = load_modbus_clients(args.modbus_clients)

    def load(path):
        return assess(path, base, parent, window, args.chunksize, not args.without_labels, authorized)

    if args.reuse:
        saved = args.reuse / MODEL_FILE
        manifest = read_json(args.reuse / "manifest.json")
        if hashes != manifest["dependencies"] or sha256(saved) != manifest["model_sha256"]:
            raise ValueError("The saved IoT candidate differs from the frozen manifest")
        choices = joblib.load(saved)
        inputs = {path.resolve(): sha256(path) for path in args.input}
        previously_seen = {digest for digests in manifest["sources"].values() for digest in digests.values()}
        entries = [("repeated_input" if digest in previously_seen else "input", path) for path, digest in inputs.items()]
        if len(set(inputs.values())) != len(args.input):
            raise ValueError("Each input capture must be distinct")
    else:
        config = read_json(args.split_file)
        paths = {role: [(args.split_file.parent / name).resolve() for name in config[role]] for role in ROLES}
        entries = [(role, path) for role in ROLES for path in paths[role]]
        inputs = {path: sha256(path) for _, path in entries}
        if len({path.stem for _, path in entries}) != len(entries) or len(set(inputs.values())) != len(entries):
            raise ValueError("Each split entry must be distinct in filename and content")
        with_novelty = bool(config.get("mqtt_novelty", False))
        candidates, counts, mqtt_normals = learn(paths["train"], args.sample_cap, args.jobs, with_novelty)
        calibration = [load(path) for path in paths["calibrate"]]
        development = [load(path) for path in paths["development"]]
        choices, comparisons = choose_models(candidates, calibration, development)
        novelty_details = None
        if with_novelty:
            novelty = learn_novelty(mqtt_normals, calibration, choices, args.jobs)
            choices["mqtt"]["novelty"] = novelty
            novelty_details = {"threshold": novelty["threshold"], "reference_shapes": novelty["reference_shapes"],
                               "calibration_budget": NOVELTY_CALIBRATION_BUDGET}
        saved = args.output_dir / MODEL_FILE
        joblib.dump(choices, saved, compress=3)
        sources = {role: {str(path): inputs[path] for path in paths[role]} for role in ROLES}
        write_json(args.output_dir / "manifest.json", {"dependencies": hashes, "model_sha256": sha256(saved),
                   "sources": sources, "split_sha256": sha256(args.split_file), "training_counts": counts,
                   "modbus_clients_sha256": policy_hash, "service_calibration_budget": SERVICE_CALIBRATION_BUDGET,
                   "mqtt_novelty": novelty_details,
                   "comparisons": comparisons, "chosen": {service: {"profile": choice["profile"],
                   "threshold": choice["threshold"]} for service, choice in choices.items()}})
        entries = [(role, path) for role, path in entries if role != "train"]
    if args.without_labels:
        export(args.output_dir, entries, load, choices)
        write_json(args.output_dir / "run.json", {"inputs": {str(path): digest for path, digest in inputs.items()},
                   "modbus_clients_sha256": policy_hash, "model_sha256": sha256(saved)})
    else:
        reports(args.output_dir, entries, load, choices, policy_hash)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coverage-run", "base-model", "training-run", "policy", "botnet-run", "web-followup", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split-file", type=Path)
    mode.add_argument("--reuse", type=Path)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--without-labels", action="store_true")
    parser.add_argument("--modbus-clients", type=Path, help="Optional authorized clients for named Modbus servers")
    for name, default in (("jobs", 6), ("chunksize", 100000), ("sample-cap", 30000)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize, args.sample_cap) < 1:
        parser.error("Require positive resource limits")
    if bool(args.input) != bool(args.reuse) or args.without_labels and args.reuse is None:
        parser.error("Use --input and optional --without-labels with --reuse")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
