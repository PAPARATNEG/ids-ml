"""Настроить и проверить пассивные детекторы Telnet и ACK рядом с сохранённой IDS."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import ids_botnet_context as botnet
import ids_flow_rules as flow_rules
import ids_http_response as http_response
import ids_http_retry as http_retry
from audit_ids_http import load_policy
from cicids_coverage import ATTACK_TARGET, DAILY_LIMIT
from preprocess_cicids2017_improved import label_to_binary
from train_ids_http import Observed, cutoff, load_capture, normals_by_day, summarize_rows, web_scores
from train_models import probabilities, read_json, sha256, write_json

RULES = {"telnet": ("pair_prior_30s", "client_prior_30s", "destinations_prior_30s"),
         "ack": ("pair_prior_30s", "receiver_prior_30s", "destination_ports_prior_30s")}
ALL_RULES = {**RULES, **flow_rules.FEATURES}
FEATURES = {**botnet.FEATURES, **flow_rules.FEATURES}


@dataclass
class Capture:
    observed: Observed
    baseline: np.ndarray
    core: np.ndarray
    branches: dict[str, botnet.Branch]
    scores: dict[str, dict[str, np.ndarray]]


def learn(entries, sample_cap, jobs, profiles):
    rng = np.random.default_rng(42)
    training = {family: ([], [], []) for family in RULES if "model" in profiles.get(family, ["model"])}
    inventory = {}
    for path, labels in entries:
        print(f"Reading training flows from {path.stem}", flush=True)
        frame = pd.read_csv(path, usecols=[*botnet.INPUT_COLUMNS, "Label"], low_memory=False)
        original, _, excluded, y = label_to_binary(frame.Label, "exclude")
        branches = botnet.build(frame)
        info = {}
        for family, branch in branches.items():
            if family not in training:
                continue
            x_parts, y_parts, weights = training[family]
            rows = branch.rows
            negative = ~excluded[rows] & (y[rows] == 0)
            positive = original.iloc[rows].isin(labels.get(family, [])).to_numpy()
            details = {}
            for value, eligible in ((0, negative), (1, positive)):
                available = np.flatnonzero(eligible)
                picked = rng.choice(available, min(sample_cap, len(available)), replace=False)
                details[str(value)] = int(len(picked))
                if len(picked):
                    x_parts.append(branch.features[picked])
                    y_parts.append(np.full(len(picked), value, dtype=np.int8))
                    weights.append(np.full(len(picked), sample_cap / len(picked), dtype=np.float64))
            info[family] = details
        inventory[path.stem] = info
    models = {}
    for family, (x_parts, y_parts, weights) in training.items():
        if not y_parts:
            continue
        y = np.concatenate(y_parts)
        if len(np.unique(y)) != 2:
            continue
        model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=15, min_child_samples=10,
                                  reg_lambda=2, deterministic=True, force_col_wise=True, n_jobs=jobs,
                                  random_state=42, verbosity=-1)
        model.fit(np.concatenate(x_parts), y, sample_weight=np.concatenate(weights))
        models[family] = model
    return models, inventory


def scores_for(branches, models, count):
    result = {}
    for family, branch in branches.items():
        profiles = {name: branch.features[:, FEATURES[family].index(name)] for name in ALL_RULES[family]}
        if family in models:
            profiles["model"] = probabilities(models[family], branch.features) if len(branch.rows) else np.empty(0)
        result[family] = {}
        for name, profile in profiles.items():
            values = np.full(count, -np.inf)
            values[branch.rows] = profile
            result[family][name] = values
    return result


def observe(path, baseline, models, chunksize, advisory_rules=(), extra_families=(), with_labels=True,
            confirm_http_responses=False):
    detector, variant, bundle, mode, _, retry_policy, _ = baseline
    obs = load_capture(path, bundle, mode, chunksize, with_labels=with_labels)
    http = web_scores(obs, detector["models"])[variant] >= detector["thresholds"][variant]
    retries = np.zeros_like(http)
    if retry_policy:
        retries = http_retry.read(path, obs.web) >= retry_policy["threshold"]
    previous = obs.rules | (obs.general_scores >= detector["general_threshold"]) | http | retries
    if set(advisory_rules) - obs.rule_flags.keys():
        raise ValueError(f"Unknown advisory rule in {path.name}")
    if confirm_http_responses:
        http[obs.web.rows] &= ~http_response.needs_confirmation(obs.web)
    core = http | retries
    for name, flag in obs.rule_flags.items():
        if name not in advisory_rules:
            core |= flag
    frame = pd.read_csv(path, usecols=botnet.INPUT_COLUMNS, low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    branches = botnet.build(frame)
    if extra_families:
        completed, valid = flow_rules.completion_times(frame)
        if "scan" in extra_families:
            branches["scan"] = flow_rules.scan(frame, completed, valid)
        if "upload" in extra_families:
            branches["upload"] = flow_rules.upload(frame, completed, valid, obs.rule_flags["persistent_upload"])
    available = obs.available.copy()
    for branch in branches.values():
        available[branch.rows] = True
    updated = replace(obs, original_available=obs.available, available=available)
    return Capture(updated, previous, core, branches, scores_for(branches, models, len(available)))


def branch_alerts(capture, family, profiles):
    flags = np.zeros_like(capture.baseline)
    for profile, threshold in profiles.items():
        flags |= capture.scores[family][profile] >= threshold
    return flags


def main_alerts(capture, general_limit):
    if general_limit is None:
        return capture.baseline
    return capture.core | (capture.observed.general_scores >= general_limit)


def alerts(capture, selections, general_limit):
    flags = main_alerts(capture, general_limit).copy()
    for family, setting in selections.items():
        flags |= branch_alerts(capture, family, setting)
    return flags


def export_alerts(output, records, settings, general_limit):
    fields = ["Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol"]
    results = []
    for _, path, capture in records:
        decisions = {"core": main_alerts(capture, general_limit),
                     **{name: branch_alerts(capture, name, profiles) for name, profiles in settings.items()}}
        mask = capture.observed.available & np.logical_or.reduce(list(decisions.values()))
        data = pd.read_csv(path, usecols=fields, dtype={"Timestamp": "string"}, low_memory=False)
        frame = data.loc[mask, fields].assign(capture=path.stem)
        frame["row_index"] = frame.index
        frame["detectors"] = ["|".join(name for name, active in zip(decisions, row) if active)
                              for row in zip(*(values[mask] for values in decisions.values()))]
        results.append(frame[["capture", "row_index", *fields, "detectors"]])
    alerts_path = output / "alerts.csv"
    exported = pd.concat(results, ignore_index=True)
    exported.to_csv(alerts_path, index=False)
    print(f"Saved {len(exported):,} alerts to {alerts_path.resolve()}", flush=True)


def fit_cutoff(references, scores, existing, minimum):
    threshold = minimum
    for capture in references:
        base = existing(capture)
        values = scores(capture)
        for _, normal in normals_by_day(capture.observed):
            allowance = max(0, int(normal.sum() * DAILY_LIMIT) - int((normal & base).sum()))
            threshold = max(threshold, cutoff(values[normal & ~base], allowance, minimum))
    return threshold


def calibrate(references, development, service_references, models, profiles, general_limit):
    settings, comparisons = {}, {}
    for family, rules in ALL_RULES.items():
        if family not in RULES and family not in profiles:
            continue
        available = (*rules, "model") if family in models else rules
        forced = profiles.get(family)
        if forced and (set(forced) - set(available)):
            raise ValueError(f"An unavailable profile was requested for {family}: {forced}")
        thresholds, combined = {}, {}
        candidate = {}
        for profile in forced or available:
            minimum = {"model": 0.0, "destinations_prior_30s": 2.0, "uploads_prior_900s": 2.0}.get(profile, 1.0)
            if family == "scan":
                minimum = 4.0

            def score(capture):
                return capture.scores[family][profile]

            def already_alerted(capture):
                return alerts(capture, settings, general_limit) | branch_alerts(capture, family, combined)

            threshold = fit_cutoff(references, score, already_alerted, minimum)
            if family == "telnet" and service_references:
                threshold = max(threshold, fit_cutoff(service_references, score,
                                lambda capture: branch_alerts(capture, family, combined), minimum))
            thresholds[profile] = threshold
            candidate[profile] = sum(int((capture.observed.known & (capture.observed.y == 1)
                                          & (already_alerted(capture) | (score(capture) >= threshold))).sum())
                                     for capture in development[family])
            if forced:
                combined[profile] = threshold
        best = max(candidate, key=candidate.get)
        settings[family] = combined if forced else {best: thresholds[best]}
        comparisons[family] = {"thresholds": thresholds, "development_detected_with_profile": candidate}
        print(f"Selected {family}: {settings[family]}", flush=True)
    return settings, comparisons


def check_telnet_service(path, capture, settings, role):
    obs = capture.observed
    if not len(obs.y) or not (obs.known & (obs.y == 0)).all() or len(capture.branches["telnet"].rows) != len(obs.y):
        raise ValueError(f"The Telnet service reference must contain only labeled benign Telnet flows: {path.name}")
    flags = branch_alerts(capture, "telnet", settings)
    rows = []
    for day, normal in normals_by_day(obs):
        total, false = int(normal.sum()), int((flags & normal).sum())
        rows.append({"role": role, "capture": path.stem, "day": str(day), "normal": total,
                     "telnet_false_alerts": false, "false_positive_rate": false / total,
                     "within_limit": false <= int(DAILY_LIMIT * total)})
    return rows


def report(output, records, settings, general_limit, service_checks=(), control_scope=None):
    metrics, daily, types, scoped = [], [], [], []
    for role, path, capture in records:
        predicted = alerts(capture, settings, general_limit)
        a, b, c = summarize_rows(role, path, capture.observed, {"baseline": capture.baseline, "botnet_ids": predicted})
        metrics.extend(a)
        daily.extend(b)
        types.extend(c)
        known_attack = capture.observed.known & (capture.observed.y == 1)
        for family, branch in capture.branches.items():
            target = branch.rows[known_attack[branch.rows]]
            if len(target):
                scoped.append({"role": role, "capture": path.stem, "family": family,
                               "attack_total": int(known_attack.sum()), "eligible_attack": len(target),
                               "baseline_detected": int(capture.baseline[target].sum()),
                               "detected": int(predicted[target].sum()), "recall": float(predicted[target].mean())})
    full = pd.DataFrame(metrics)
    full.to_csv(output / "metrics_by_capture.csv", index=False)
    pd.DataFrame(daily).to_csv(output / "metrics_by_day.csv", index=False)
    pd.DataFrame(types).to_csv(output / "metrics_by_type.csv", index=False)
    pd.DataFrame(scoped).to_csv(output / "metrics_by_candidate_scope.csv", index=False)
    if service_checks:
        pd.DataFrame(service_checks).to_csv(output / "telnet_service_checks.csv", index=False)
    print(full[full.role != "calibration"][["role", "capture", "variant", "normal", "fp", "attack", "tp", "recall"]]
          .to_string(index=False), flush=True)
    normal_checks = [row for row in daily if row["role"] == "control" and row["variant"] == "botnet_ids"]
    attack_checks = [row for row in types if row["role"] == "control" and row["variant"] == "botnet_ids"]
    service_controls = [row for row in service_checks if row["role"] == "control"]
    clean_checks = [*normal_checks, *service_controls]
    result = {"status": goal_status(clean_checks, attack_checks), "normal_days": len(normal_checks),
              "telnet_normal_days": len(service_controls), "attack_checks": len(attack_checks), "selected": settings,
              "general_threshold": general_limit}
    if control_scope:
        targeted = [row for row in attack_checks
                    if row["capture"] not in control_scope or control_scope[row["capture"]] == row["category"]]
        targeted.extend(row for row in scoped if row["role"] == "control"
                        and control_scope.get(row["capture"]) == row["family"])
        checked = {row["capture"] for row in targeted}
        result["scoped_goal_status"] = goal_status(clean_checks, targeted) if control_scope.keys() <= checked else "partial_coverage"
        result["scoped_captures"] = control_scope
    write_json(output / "result.json", result)


def goal_status(normal_checks, attack_checks):
    if any(not row["within_limit"] for row in normal_checks) or any(row["recall"] < ATTACK_TARGET for row in attack_checks):
        return "thresholds_exceeded"
    return "passed" if normal_checks and attack_checks else "partial_coverage"


def source_paths(split_file):
    split = read_json(split_file)
    parent = split_file.parent
    train = [((parent / item["path"]).resolve(), item.get("positive", {})) for item in split["train"]]
    calibration = [(parent / value).resolve() for value in split["calibrate"]]
    development = {family: [(parent / value).resolve() for value in split["development"].get(family, [])]
                   for family in ALL_RULES}
    inputs = [(parent / value).resolve() for value in split["control"]]
    service_references = [(parent / value).resolve() for value in split.get("telnet_service_calibrate", [])]
    service_controls = [(parent / value).resolve() for value in split.get("telnet_service_control", [])]
    return split, train, calibration, development, inputs, service_references, service_controls


def load_saved_botnet(run_path, http_policy):
    prior = read_json(run_path / "manifest.json")
    model_path = run_path / "botnet_detector.joblib"
    if (prior["model_sha256"] != sha256(model_path) or prior["context_sha256"] != sha256(botnet.__file__)
            or prior["http_policy_sha256"] != sha256(http_policy)
            or ("flow_rules_sha256" in prior and prior["flow_rules_sha256"] != sha256(flow_rules.__file__))
            or ("http_response_sha256" in prior and prior["http_response_sha256"] != sha256(http_response.__file__))):
        raise ValueError("The saved botnet policy differs from its manifest")
    artifact = joblib.load(model_path)
    artifact["settings"] = {family: ({setting["profile"]: setting["threshold"]} if "profile" in setting else setting)
                            for family, setting in artifact["settings"].items()}
    return artifact, prior


def run(args):
    baseline = load_policy(args)
    previous_inputs = baseline[4] | baseline[6]
    if args.reuse:
        artifact, prior = load_saved_botnet(args.reuse, args.policy)
        settings = artifact["settings"]
        earlier = set(prior["source_hashes"].values()) | set(prior["control_hashes"].values()) | previous_inputs
        records = [("repeated_control" if sha256(path) in earlier else "control", path,
                    observe(path, baseline, artifact["models"], args.chunksize, artifact.get("advisory_rules", ()),
                            settings.keys() & flow_rules.FEATURES.keys(), with_labels=not args.without_labels,
                            confirm_http_responses=artifact.get("confirm_http_responses", False)))
                   for path in args.input]
        general_limit = artifact.get("general_threshold")
        if args.export_alerts or args.without_labels:
            export_alerts(args.output_dir, records, settings, general_limit)
        if not args.without_labels:
            report(args.output_dir, records, settings, general_limit)
        return

    split, train, calibration, development, inputs, service_refs, service_tests = source_paths(args.split)
    paths = {path for path, _ in train} | set(calibration) | {path for values in development.values() for path in values}
    paths.update(service_refs)
    hashes = {str(path): sha256(path) for path in paths}
    control_hashes = {str(path): sha256(path) for path in [*inputs, *service_tests]}
    if (len(set(control_hashes.values())) != len(inputs) + len(service_tests)
            or set(control_hashes.values()) & (set(hashes.values()) | previous_inputs)):
        raise ValueError("A control capture overlaps fitting, calibration or an earlier HTTP run")
    control_scope = split.get("control_scope", {})
    if control_scope.keys() - {path.stem for path in inputs} or any(not value for value in control_scope.values()):
        raise ValueError("Control scopes must name a control capture and a family or attack label")
    profiles = split.get("profiles", {})
    if profiles.keys() - ALL_RULES.keys() or any(not values or len(set(values)) != len(values) for values in profiles.values()):
        raise ValueError("Supply distinct, non-empty profiles for each configured botnet family")
    extra_families = profiles.keys() & flow_rules.FEATURES.keys()
    legacy = split.get("legacy", {})
    advisory_rules = legacy.get("advisory_rules", ())
    confirm_http_responses = split.get("confirm_http_responses", False)
    if (advisory_rules or confirm_http_responses) and not legacy.get("calibrate_general"):
        raise ValueError("Corroboration rules require recalibrating the general branch")
    if "upload" in extra_families and "persistent_upload" not in advisory_rules:
        raise ValueError("The corroborated upload branch requires moving persistent_upload out of standalone rules")
    models, inventory = learn(train, args.sample_cap, args.jobs, profiles)
    observed = {}
    development_paths = list(dict.fromkeys(path for values in development.values() for path in values))

    def score_capture(path):
        return observe(path, baseline, models, args.chunksize, advisory_rules, extra_families,
                       confirm_http_responses=confirm_http_responses)

    for path in dict.fromkeys([*calibration, *development_paths, *service_refs]):
        print(f"Scoring calibration or development capture {path.stem}", flush=True)
        observed[path] = score_capture(path)
    references = [observed[path] for path in calibration]
    for path in service_refs:
        check_telnet_service(path, observed[path], {}, "calibration")
    general_limit = None
    if legacy.get("calibrate_general"):
        general_limit = fit_cutoff(references, lambda row: row.observed.general_scores,
                                   lambda row: row.core, baseline[0]["general_threshold"])
        print(f"Recalibrated general threshold: {general_limit:.10g}", flush=True)
    selected, comparisons = calibrate(references,
                                      {key: [observed[path] for path in val] for key, val in development.items()},
                                      [observed[path] for path in service_refs], models, profiles, general_limit)
    model_path = args.output_dir / "botnet_detector.joblib"
    joblib.dump({"models": models, "settings": selected, "general_threshold": general_limit,
                 "advisory_rules": advisory_rules, "confirm_http_responses": confirm_http_responses},
                model_path, compress=3)
    manifest = {"source_hashes": hashes, "control_hashes": control_hashes,
                "model_sha256": sha256(model_path), "context_sha256": sha256(botnet.__file__),
                "http_policy_sha256": sha256(args.policy), "training": inventory, "comparisons": comparisons,
                "settings": selected, "general_threshold": general_limit, "advisory_rules": advisory_rules,
                "control_scope": control_scope, "split_sha256": sha256(args.split)}
    if extra_families:
        manifest["flow_rules_sha256"] = sha256(flow_rules.__file__)
    if confirm_http_responses:
        manifest["http_response_sha256"] = sha256(http_response.__file__)
        manifest["http_response_confirmation"] = {"min_server_bytes": http_response.MIN_SERVER_BYTES,
                                                 "min_response_ratio": http_response.MIN_RESPONSE_RATIO}
    write_json(args.output_dir / "manifest.json", manifest)
    records = [("calibration", path, observed[path]) for path in calibration]
    records.extend(("development", path, observed[path]) for path in development_paths)
    for path in inputs:
        print(f"Scoring control capture {path.stem}", flush=True)
        records.append(("control", path, score_capture(path)))
    service_checks = [row for path in service_refs
                      for row in check_telnet_service(path, observed[path], selected["telnet"], "calibration")]
    for path in service_tests:
        capture = score_capture(path)
        service_checks.extend(check_telnet_service(path, capture, selected["telnet"], "control"))
    report(args.output_dir, records, selected, general_limit, service_checks, control_scope)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coverage-run", "base-model", "training-run", "policy", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--input", type=Path, action="append")
    parser.add_argument("--export-alerts", action="store_true", help="include an alerts.csv for a saved policy")
    parser.add_argument("--without-labels", action="store_true", help="export alerts without reading labels or reporting metrics")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--sample-cap", type=int, default=35000)
    parser.add_argument("--chunksize", type=int, default=100000)
    args = parser.parse_args(argv)
    if bool(args.split) == bool(args.reuse) or bool(args.input) != bool(args.reuse):
        parser.error("Supply --split for training, or --reuse and --input for evaluation")
    if (args.export_alerts or args.without_labels) and not args.reuse:
        parser.error("Alert export requires a saved policy with --reuse")
    if min(args.jobs, args.sample_cap, args.chunksize) < 1:
        parser.error("Require positive resource limits")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
