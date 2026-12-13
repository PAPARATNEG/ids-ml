"""Применить сохранённое расширение HTTP и оценить его на отдельных размеченных захватах."""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import ids_http_context as web
import ids_http_retry as retry
from train_ids_http import load_capture, summarize_rows, web_scores
from train_models import read_json, sha256, write_json
from validate_cicids_external import freeze


def load_policy(args):
    frozen = read_json(args.policy)
    source = args.training_run / "manifest.json"
    artifact = args.training_run / "http_models.joblib"
    manifest = read_json(source)
    if (manifest["status"] != "completed" or frozen["training_manifest_sha256"] != sha256(source)
            or manifest["model_sha256"] != sha256(artifact) or manifest["base_model_sha256"] != sha256(args.base_model)
            or manifest["feature_script_sha256"] != sha256(web.__file__)):
        raise ValueError("A saved experiment artifact differs from the frozen policy")
    detector = joblib.load(artifact)
    variant = frozen["variant"]
    if tuple(detector["features"]) != web.FEATURES or variant not in detector["thresholds"]:
        raise ValueError("The saved HTTP feature order or variant is unknown")
    policy, _ = freeze(args.coverage_run, manifest.get("fold", 0))
    bundle = joblib.load(args.base_model)
    if bundle["fold"] != policy["fold"]:
        raise ValueError("The base fold differs from the archived policy")
    base_manifest = read_json(args.base_model.parent / "manifest.json")
    split_path = base_manifest["parameters"]["split"]
    base_split = Path(split_path)
    if not base_split.is_file() and "\\" in split_path:
        base_split = Path(PureWindowsPath(split_path).as_posix())
    if base_manifest["status"] != "completed" or sha256(base_split) != base_manifest["split_sha256"]:
        raise ValueError("The base model capture split changed")
    earlier = set(manifest["sources"].values()) | set(policy["archived_input_sha256"])
    earlier.update(item["sha256"] for group in read_json(base_split).values() for item in group)
    extra = frozen.get("unanswered_tcp")
    if extra and (extra["script_sha256"] != sha256(retry.__file__) or not np.isfinite(extra["threshold"])
                  or extra["threshold"] < 1):
        raise ValueError("The unanswered TCP rule differs from the frozen policy")
    return detector, variant, bundle, policy["mode"], earlier, extra, set(frozen.get("comparison_sha256", []))


def audit(args):
    detector, variant, bundle, mode, earlier, retry_policy, comparison = load_policy(args)
    sources = [(path, sha256(path)) for path in args.input]
    if len({digest for _, digest in sources}) != len(sources) or len({path.stem for path, _ in sources}) != len(sources):
        raise ValueError("The audit inputs must be distinct captures")
    if earlier.intersection(digest for _, digest in sources):
        raise ValueError("The independent audit requires captures outside the completed experiment")
    report, daily, types = [], [], []
    baseline = bundle["thresholds"][mode.removeprefix("hybrid_ml_")]
    result_name = f"{variant}_with_retries" if retry_policy else variant
    for path, digest in sources:
        print(f"Auditing {path.stem}", flush=True)
        capture = load_capture(path, bundle, mode, args.chunksize)
        if not capture.known.any() or sha256(path) != digest:
            raise ValueError(f"Missing labels or changed audit data: {path}")
        score = web_scores(capture, detector["models"])[variant]
        extra = score >= detector["thresholds"][variant]
        original = capture.rules | (capture.general_scores >= baseline)
        combined = capture.rules | (capture.general_scores >= detector["general_threshold"]) | extra
        if retry_policy:
            combined |= retry.read(path, capture.web) >= retry_policy["threshold"]
        role = "repeated_control" if digest in comparison else "independent"
        rows, dates, cats = summarize_rows(role, path, capture, {"baseline": original, result_name: combined})
        report.extend(rows)
        daily.extend(dates)
        types.extend(cats)
    pd.DataFrame(report).to_csv(args.output_dir / "metrics_by_capture.csv", index=False)
    pd.DataFrame(daily).to_csv(args.output_dir / "metrics_by_day.csv", index=False)
    pd.DataFrame(types).to_csv(args.output_dir / "metrics_by_type.csv", index=False)
    benign = [row for row in daily if row["variant"] == result_name]
    attacks = [row for row in types if row["variant"] == result_name]
    failed = any(not row["within_limit"] for row in benign) or any(not row["meets_target"] for row in attacks)
    status = "thresholds_exceeded" if failed else "passed" if benign and attacks else "partial_coverage"
    write_json(args.output_dir / "result.json", {"status": status, "variant": result_name,
               "policy_sha256": sha256(args.policy), "captures": {str(path): digest for path, digest in sources},
               "benign_days": len(benign), "attack_types": sorted({row["category"] for row in attacks}),
               "fresh_benign_days": sum(row["role"] == "independent" for row in benign),
               "fresh_attack_types": sorted({row["category"] for row in attacks if row["role"] == "independent"})})
    print(pd.DataFrame(report)[["capture", "variant", "normal", "fp", "attack", "tp", "recall"]].to_string(index=False),
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("coverage-run", "base-model", "training-run", "policy", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize) < 1:
        parser.error("Require positive resource limits")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.jobs):
        audit(args)


if __name__ == "__main__":
    main()
