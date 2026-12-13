"""Сравнить правила тревог CICIDS2017 при лимите 0,1% ложных тревог на каждом отложенном дне."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cic_web_burst as web
import replay_ids as replay
from botnet_experiment import threshold_for_fpr
from cicids_all_days import load_day, no_overlap, reserve
from preprocess_cicids2017_improved import DAYS
from train_models import probabilities, read_json, sha256, write_json

BUDGET = 0.001
WINDOWS = (30, 60)


@dataclass(frozen=True)
class Mode:
    web_window: int | None = None
    web_budget: float = 0
    web_margin: float = 1
    web_min_count: int = 1
    web_port: int | None = None
    general_budget: float | None = None
    general_min_score: float = 0


MODES = {
    "general_strict": Mode(general_budget=BUDGET / 10),
    "web_30s": Mode(web_window=30, web_budget=BUDGET),
    "web_60s": Mode(web_window=60, web_budget=BUDGET),
    "web_30s_guard": Mode(web_window=30, web_budget=BUDGET, web_margin=1.5),
    "web_60s_guard": Mode(web_window=60, web_budget=BUDGET, web_margin=1.5),
    "web_60s_zero_on_reference": Mode(web_window=60),
    "mixed_even_30s": Mode(web_window=30, web_budget=BUDGET / 2, general_budget=BUDGET / 2),
    "mixed_web_first_60s": Mode(web_window=60, web_budget=BUDGET * 0.8, general_budget=BUDGET * 0.2),
    "mixed_guard_60s": Mode(web_window=60, web_budget=BUDGET * 0.8, web_margin=1.5,
                            general_budget=BUDGET * 0.2, general_min_score=0.99),
    "web_60s_floor_720": Mode(web_window=60, web_budget=BUDGET, web_min_count=720),
    "web_60s_floor_900": Mode(web_window=60, web_budget=BUDGET, web_min_count=900),
    "http_60s": Mode(web_window=60, web_budget=BUDGET, web_port=80),
}


@dataclass(frozen=True)
class Policy:
    general: float | None = None
    web_window: int | None = None
    web_count: int | None = None
    web_port: int | None = None


@dataclass
class Observed:
    general: np.ndarray
    history: dict[tuple[int, int | None], np.ndarray]
    labels: pd.Series
    known: np.ndarray
    target: np.ndarray

    @property
    def available(self):
        return np.isfinite(self.general) | np.isfinite(self.history[30, None])


def cutoff_for_normals(scores, budget):
    scores = np.asarray(scores, dtype=np.float64)
    if not len(scores):
        raise ValueError("Every calibration reference must contain benign flows")
    # Потоки вне области веб-детектора входят в знаменатель и не формируют тревог этой ветви.
    scores = np.where(np.isnan(scores), 0.0, scores)
    threshold, _ = threshold_for_fpr(np.zeros(len(scores), dtype=np.int8), scores, budget)
    return threshold


def alerts(policy, general, history):
    result = np.zeros(len(general), dtype=bool)
    if policy.general is not None:
        result |= general >= policy.general
    if policy.web_window is not None:
        result |= history[policy.web_window, policy.web_port] >= policy.web_count
    return result


def fit_policy(mode, normal_web, validation, normal_general, original_general_cut):
    web_count = general_cut = None
    web_profile = (mode.web_window, mode.web_port)
    if mode.web_window is not None:
        cutoff = max(cutoff_for_normals(history[web_profile], mode.web_budget)
                     for history in normal_web.values())
        web_count = max(mode.web_min_count, math.ceil(mode.web_margin * cutoff))
    if mode.general_budget is not None:
        general_cut = max(original_general_cut, mode.general_min_score,
                          cutoff_for_normals(normal_general, mode.general_budget))
    policy = Policy(general_cut, mode.web_window, web_count, mode.web_port)
    web_reference = {}
    if mode.web_window is not None:
        for day, history in normal_web.items():
            scores = history[web_profile]
            fp = int((scores >= web_count).sum())
            if fp > math.floor(mode.web_budget * len(scores)):
                raise RuntimeError(f"Web reference budget exceeded on {day}")
            web_reference[day] = {"normal": len(scores), "web_fp": fp}
    general_fp = int((normal_general >= general_cut).sum()) if general_cut is not None else 0
    if mode.general_budget is not None and general_fp > math.floor(mode.general_budget * len(normal_general)):
        raise RuntimeError(f"General reference budget exceeded on {validation}")
    joint_fp = int(alerts(policy, normal_general, normal_web[validation]).sum())
    if joint_fp > math.floor(BUDGET * len(normal_general)):
        raise RuntimeError(f"Combined reference budget exceeded on {validation}")
    return policy, {"by_web_reference": web_reference, "validation_normal": len(normal_general),
                    "validation_general_fp": general_fp, "validation_combined_fp": joint_fp}


def load_inputs(args, manifest, archive):
    samples, observed, bundles, positions = {}, {}, {}, {}
    features = archive["features"]
    for day in DAYS:
        print(f"Scoring historical {day}", flush=True)
        path = args.cicids_dir / f"{day}.csv"
        model = args.folds / "models" / f"{day}.joblib"
        expected = archive["folds"][day]
        if sha256(model) != expected["model_sha256"]:
            raise ValueError(f"Historical model changed: {model}")
        bundle = replay.use_bundle(model)
        validation = bundle["validation_day"]
        if (bundle["test_day"] != day or bundle["feature_columns"] != features
                or set(bundle["train_days"]) != set(DAYS) - {day, validation}
                or validation == day or validation != expected["validation_day"]
                or bundle["threshold"] != expected["threshold"]):
            raise ValueError(f"The archive does not describe the held-out model for {day}")
        sample, info = load_day(path, features, args.chunksize)
        if info != archive["days"][day]:
            raise ValueError(f"Historical capture changed: {path}")
        scores = replay.score_cicids(path, bundle, args.chunksize, WINDOWS)
        labels, known, y = replay.read_labels(path, "cicids2017", len(scores.general))
        if sha256(path) != info["sha256"]:
            raise ValueError(f"Capture changed during scoring: {path}")
        index = np.flatnonzero(known & np.isfinite(scores.general))
        if (not np.array_equal(y[index], sample.y)
                or not np.array_equal(labels.iloc[index].to_numpy(dtype=str), sample.labels)):
            raise RuntimeError(f"Calibration rows and replay scores are out of alignment on {day}")
        samples[day], bundles[day], positions[day] = sample, bundle, index
        history = {(window, None): values for window, values in scores.history.items()}
        history[60, 80] = np.where(scores.web_destination_port == 80, scores.history[60], np.nan)
        observed[day] = Observed(scores.general, history, labels, known, y)
        manifest["captures"][day] = {"path": str(path.resolve()), "sha256": info["sha256"],
            "model": str(model.resolve()), "model_sha256": expected["model_sha256"],
            "general_train_days": bundle["train_days"], "general_validation_day": validation}
    return samples, observed, bundles, positions


def calibrate(args, samples, observed, bundles, positions, archive):
    historic = read_json(args.web_policy)
    frozen_cut = replay.default_web_threshold(historic)
    references = {day: web.capture_frame(args.cicids_dir / f"{day}.csv", 2017, "normal", archive["features"],
                                         args.chunksize) for day in web.REFERENCE}
    if {day: ref.meta["sha256"] for day, ref in references.items()} != {
            day: ref["sha256"] for day, ref in historic["reference"].items()}:
        raise ValueError("Baseline web references differ from the frozen policy")
    policies, audit = {}, {}
    for test in DAYS:
        bundle = bundles[test]
        validation = bundle["validation_day"]
        reserved = reserve(samples[test])
        normal_web, normal_masks, overlap = {}, {}, {}
        for day in DAYS:
            if day == test:
                continue
            sample = samples[day]
            keep, overlap[day] = no_overlap(sample, reserved)
            normal_masks[day] = keep & (sample.y == 0)
            index = positions[day][normal_masks[day]]
            normal_web[day] = {window: scores[index] for window, scores in observed[day].history.items()}
        normal_general = probabilities(bundle["pipeline"], samples[validation].x[normal_masks[validation]])
        old_general_cut = bundle["threshold"]
        old_validation = archive["folds"][test]["selected_validation_metrics"]
        if (not np.isfinite(normal_general).all() or len(normal_general) != old_validation["normal"]
                or int((normal_general >= old_general_cut).sum()) != old_validation["fp"]):
            raise RuntimeError(f"Archived general validation decisions did not reproduce on {test}")
        baseline_refs = {day: ref for day, ref in references.items() if day != test}
        individual, _ = web.calibrate(list(baseline_refs.values()), historic["primary_calibration_budget"])
        baseline_cut = float(individual[web.FEATURES.index(web.PRIMARY)])
        if test not in references and baseline_cut != frozen_cut:
            raise RuntimeError(f"Archived web threshold did not reproduce on {test}")
        policies[test] = {"baseline_combined": Policy(old_general_cut, 30, math.ceil(baseline_cut)),
                          "baseline_web_only": Policy(web_window=30, web_count=math.ceil(baseline_cut))}
        controls = {}
        for name, mode in MODES.items():
            policies[test][name], controls[name] = fit_policy(mode, normal_web, validation,
                                                              normal_general, old_general_cut)
        audit[test] = {"baseline_web_reference_days": list(baseline_refs), "web_reference_days": list(normal_web),
                       "general_validation_day": validation, "overlap_removed_by_reference": overlap,
                       "policies": {name: asdict(value) for name, value in policies[test].items()},
                       "reference_checks": controls}
    write_json(args.output_dir / "calibration.json", {"false_positive_budget": BUDGET, "folds": audit})
    return policies


def evaluate(output, observed, policies):
    daily, by_attack = [], []
    for day, capture in observed.items():
        decisions = {name: alerts(policy, capture.general, capture.history) for name, policy in policies[day].items()}
        rows, attacks = replay.evaluate_decisions(day, "cicids2017", capture.available, decisions,
                                                   capture.labels, capture.known, capture.target)
        for row in rows:
            row["fp_limit"] = math.floor(row["normal"] * BUDGET)
            row["within_daily_budget"] = row["normal"] > 0 and row["fp"] <= row["fp_limit"]
        daily.extend(rows)
        by_attack.extend(attacks)
    daily = pd.DataFrame(daily).rename(columns={"capture": "test_day", "decision": "mode"})
    by_attack = pd.DataFrame(by_attack).rename(columns={"capture": "test_day", "decision": "mode"})
    daily.to_csv(output / "metrics_by_day.csv", index=False)
    by_attack.to_csv(output / "metrics_by_attack_type.csv", index=False)
    summary = []
    for mode, group in daily.groupby("mode", sort=False):
        confusion = {key: int(group[key].sum()) for key in ("tp", "fp", "fn", "tn")}
        summary.append({"mode": mode, **replay.metrics(confusion), "days_within_budget": int(group["within_daily_budget"].sum()),
                        "all_days_within_budget": bool(group["within_daily_budget"].all()),
                        "worst_daily_fpr": group["false_positive_rate"].max()})
    overview = pd.DataFrame(summary)
    overview.to_csv(output / "summary.csv", index=False)
    print(overview[["mode", "tp", "fp", "recall", "worst_daily_fpr", "days_within_budget"]].to_string(index=False),
          flush=True)
    return overview


def save_fixed_web_policy(output, policies, overview, captures):
    candidates = []
    for row in overview.itertuples(index=False):
        if not row.all_days_within_budget:
            continue
        settings = {fold[row.mode] for fold in policies.values()}
        if len(settings) == 1:
            policy = settings.pop()
            if policy.general is None and policy.web_window is not None:
                candidates.append((row, policy))
    if not candidates:
        return None
    result, policy = max(candidates, key=lambda pair: (pair[0].tp, -pair[0].fp))
    rule = replay.WebOnlyPolicy(policy.web_window, policy.web_count, policy.web_port)
    write_json(output / "web_only_policy.json", {"selected_mode": result.mode,
        "general_score_use": "annotation_only", "web_rule": asdict(rule), "false_positive_budget": BUDGET,
        "historical_worst_daily_fpr": float(result.worst_daily_fpr),
        "selection_scope": "Historical CICIDS2017; highest recall among fixed web-only modes meeting the daily limit",
        "selection_capture_sha256": {day: capture["sha256"] for day, capture in captures.items()}})
    return result.mode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cicids-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--folds", type=Path, default=Path("runs/cicids_all_days"))
    parser.add_argument("--web-policy", type=Path, default=Path("runs/cic_web_burst/frozen.json"))
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize) < 1:
        parser.error("Require positive jobs and chunksize")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "scope": "Historical CICIDS2017 weekday comparison",
                "false_positive_budget": BUDGET, "windows_seconds": list(WINDOWS), "captures": {},
                "mode_definitions": {name: asdict(mode) for name, mode in MODES.items()},
                "script_sha256": sha256(__file__), "replay_sha256": sha256(replay.__file__),
                "folds_manifest_sha256": sha256(args.folds / "manifest.json"), "web_policy_sha256": sha256(args.web_policy)}
    status_path = args.output_dir / "manifest.json"
    write_json(status_path, manifest)
    try:
        archive = read_json(args.folds / "manifest.json")
        if archive["status"] != "completed":
            raise ValueError("The historical model archive is incomplete")
        with threadpool_limits(limits=args.jobs):
            samples, observed, bundles, positions = load_inputs(args, manifest, archive)
            policies = calibrate(args, samples, observed, bundles, positions, archive)
        del samples, bundles, positions
        overview = evaluate(args.output_dir, observed, policies)
        manifest["selected_fixed_web_mode"] = save_fixed_web_policy(args.output_dir, policies, overview,
                                                                   manifest["captures"])
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(status_path, manifest)


if __name__ == "__main__":
    main()
