"""Проверить перенос порога, настроенного на обычном трафике, между типами трафика TII."""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cicids_transfer_shared import MODES, REFERENCE_BUDGET, chunks
from cicids_coverage import DAILY_LIMIT
from compare_ids_budgets import cutoff_for_normals
from train_models import probabilities, read_json, sha256, write_json


def load_models(run, source):
    manifest = read_json(run / "manifest.json")
    if manifest["status"] != "completed" or manifest["test"]["tii"]["sha256"] != sha256(source):
        raise ValueError("Expected the complete, hash-verified TII transfer run")
    models = {}
    for name in MODES:
        path = run / f"{name}.joblib"
        if manifest["models"][name] != sha256(path):
            raise ValueError(f"Model differs from the frozen artifact: {path}")
        models[name] = joblib.load(path)["pipeline"]
    return models, manifest


def collect_scores(models, source, fields, batch):
    stats = Counter()
    scores = defaultdict(list)
    for core, full, labels, ordinary in chunks(source, "tii", fields, batch, stats):
        group = pd.DataFrame({"category": labels, "ordinary": ordinary}).groupby(
            ["category", "ordinary"], observed=True).indices
        for name, matrix in zip(MODES, (core, full)):
            score = probabilities(models[name], matrix)
            for (category, benign), positions in group.items():
                scores[name, category, bool(benign)].append(score[positions])
    return {key: np.concatenate(parts) for key, parts in scores.items()}, dict(stats)


def experiment(scores, output, source_info):
    ordinary = sorted({category for (_, category, benign) in scores if benign})
    attack = sorted({category for (_, category, benign) in scores if not benign})
    if len(ordinary) < 2 or not attack:
        raise ValueError("Expected multiple normal types and separate attack types")
    frozen, out, summary = [], [], []
    for i in range(2):
        calibration, test = ordinary[i::2], ordinary[1 - i::2]
        cutoffs = {name: max(cutoff_for_normals(scores[name, category, True], REFERENCE_BUDGET)
                             for category in calibration) for name in MODES}
        checks = {}
        for name, threshold in cutoffs.items():
            checks[name] = {}
            for category in calibration:
                values = scores[name, category, True]
                false = int((values >= threshold).sum())
                if false > math.floor(len(values) * REFERENCE_BUDGET):
                    raise RuntimeError(f"Calibration limit exceeded on {category}")
                checks[name][category] = {"normal": len(values), "fp": false}
        frozen.append({"split": i, "calibration_benign_types": calibration, "test_benign_types": test,
                       "thresholds": cutoffs, "calibration_checks": checks})
    write_json(output / "frozen_thresholds.json", {**source_info, "rule": "Alternate sorted benign types in two disjoint splits",
               "budget_per_calibration_type": REFERENCE_BUDGET, "splits": frozen})
    for split in frozen:
        for name, cut in split["thresholds"].items():
            ordinary_rows, attack_rows = [], []
            for benign, categories in ((True, split["test_benign_types"]), (False, attack)):
                for category in categories:
                    values = scores[name, category, benign]
                    hits = int((values >= cut).sum())
                    row = {"split": split["split"], "model": name, "category": category,
                           "kind": "benign" if benign else "attack", "rows": len(values), "alerts": hits,
                           "alert_rate": hits / len(values)}
                    (ordinary_rows if benign else attack_rows).append(row)
                    out.append(row)
            summary.append({"split": split["split"], "model": name,
                            "normal": sum(row["rows"] for row in ordinary_rows),
                            "fp": sum(row["alerts"] for row in ordinary_rows),
                            "worst_benign_alert_rate": max(row["alert_rate"] for row in ordinary_rows),
                            "benign_types_within_limit": sum(row["alert_rate"] <= DAILY_LIMIT for row in ordinary_rows),
                            "tested_benign_types": len(ordinary_rows),
                            "attack": sum(row["rows"] for row in attack_rows),
                            "tp": sum(row["alerts"] for row in attack_rows),
                            "recall": (sum(row["alerts"] for row in attack_rows) / sum(row["rows"] for row in attack_rows)),
                            "attack_types_at_80pct": sum(row["alert_rate"] >= 0.8 for row in attack_rows),
                            "tested_attack_types": len(attack_rows)})
    pd.DataFrame(out).to_csv(output / "metrics_by_category.csv", index=False)
    result = pd.DataFrame(summary)
    result.to_csv(output / "summary.csv", index=False)
    print(result.to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize) < 1:
        parser.error("Require positive jobs and chunk size")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.jobs):
        models, manifest = load_models(args.transfer_run, args.input)
        scores, stats = collect_scores(models, args.input, manifest["shared_columns"], args.chunksize)
    if sha256(args.input) != manifest["test"]["tii"]["sha256"]:
        raise ValueError("The TII archive changed during scoring")
    experiment(scores, args.output_dir, {"input_sha256": manifest["test"]["tii"]["sha256"],
               "transfer_manifest_sha256": sha256(args.transfer_run / "manifest.json"), "scorer_sha256": sha256(__file__),
               "stats": stats, "scope": "Fixed models, target-domain benign calibration by subtype. This is not a daily mixed traffic audit."})


if __name__ == "__main__":
    main()
