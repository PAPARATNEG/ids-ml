"""Сравнить сохранённую IDS с правилом веб-корреляции на размеченных выгрузках потоков."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_ids_http import load_policy
from ids_flow_rules import FEATURES as EXTRA_FAMILIES
from ids_http_context import FEATURES, WEB_PORTS, WebFlows
from ids_http_response import needs_confirmation
from ids_http_retry import ENDPOINT_FIELDS
from train_ids_botnet import alerts, goal_status, load_saved_botnet, observe
from train_ids_http import summarize_rows
from train_models import read_json, sha256, write_json


def followup_rows(endpoints: pd.DataFrame, observed: WebFlows, anchors: np.ndarray, window_seconds: int) -> np.ndarray:
    """Вернуть строки потоков, перед которыми уже была тревога по тому же веб-сервису."""
    rows = observed.rows
    anchor = anchors[rows]
    if not anchor.any():
        return np.empty(0, dtype=np.int64)
    selected = endpoints.iloc[rows]
    src, dst = selected[["Src IP", "Dst IP"]].astype("string").apply(lambda col: col.str.strip()).to_numpy().T
    sport, dport = selected[["Src Port", "Dst Port"]].to_numpy(dtype=np.int64).T
    reverse = np.isin(sport, WEB_PORTS) & ~np.isin(dport, WEB_PORTS)
    pair = pd.DataFrame({"client": np.where(reverse, dst, src), "server": np.where(reverse, src, dst),
                         "port": np.where(reverse, sport, dport)})
    events = pd.DataFrame({"flow": np.arange(len(rows)), "completed": observed.completed_us,
                           "pair": pd.util.hash_pandas_object(pair, index=False).to_numpy()})
    events = events.sort_values("completed", kind="stable")
    previous = events.loc[anchor[events.flow], ["completed", "pair"]].rename(columns={"completed": "previous"})
    matched = pd.merge_asof(events, previous, by="pair", left_on="completed", right_on="previous",
                            allow_exact_matches=False, tolerance=window_seconds * 1_000_000)
    data_in_both_directions = ((observed.features[:, FEATURES.index("client_bytes")] > 0)
                               & (observed.features[:, FEATURES.index("server_bytes")] > 0))
    eligible = data_in_both_directions & ~needs_confirmation(observed)
    return rows[matched.loc[matched.previous.notna() & eligible[matched.flow], "flow"].to_numpy(dtype=np.int64)]


def run(args):
    base = load_policy(args)
    artifact, model_manifest = load_saved_botnet(args.botnet_run, args.policy)
    development = read_json(args.development)
    window = int(development["window_seconds"])
    if (development["parent_policy_sha256"] != model_manifest["model_sha256"] or window < 1
            or artifact.get("general_threshold") is None or not artifact.get("confirm_http_responses")):
        raise ValueError("Expected the saved IDS and the frozen response-aware follow-up experiment")
    seen = (set(development["sources"].values()) | set(model_manifest["source_hashes"].values())
            | set(model_manifest["control_hashes"].values()) | base[4] | base[6])
    inputs = {path: sha256(path) for path in args.input}
    if len(set(inputs.values())) != len(args.input) or len({path.stem for path in inputs}) != len(inputs):
        raise ValueError("Each input must be a distinct capture with a unique filename")

    summaries, days, categories = [], [], []
    for path, digest in inputs.items():
        role = "repeated_control" if digest in seen else "control"
        settings = artifact["settings"]
        capture = observe(path, base, artifact["models"], args.chunksize, artifact.get("advisory_rules", ()),
                          settings.keys() & EXTRA_FAMILIES.keys(), confirm_http_responses=True)
        if not capture.observed.known.any():
            raise ValueError(f"No verified labels in {path.name}")
        endpoints = pd.read_csv(path, usecols=ENDPOINT_FIELDS, low_memory=False)
        general_threshold = artifact["general_threshold"]
        original = alerts(capture, settings, general_threshold)
        expanded = original.copy()
        rows = followup_rows(endpoints, capture.observed.web, capture.observed.general_scores >= general_threshold, window)
        expanded[rows] = True
        a, b, c = summarize_rows(role, path, capture.observed, {"saved_ids": original, "web_followup": expanded})
        summaries.extend(a)
        days.extend(b)
        categories.extend(c)

    frame = pd.DataFrame(summaries)
    frame.to_csv(args.output_dir / "metrics_by_capture.csv", index=False)
    pd.DataFrame(days).to_csv(args.output_dir / "metrics_by_day.csv", index=False)
    pd.DataFrame(categories).to_csv(args.output_dir / "metrics_by_type.csv", index=False)
    trials = [row for row in categories if row["role"] == "control" and row["variant"] == "web_followup"
              and "sql injection" in row["category"].casefold().replace("_", " ")]
    normal_checks = [row for row in days if row["role"] == "control" and row["variant"] == "web_followup"]
    write_json(args.output_dir / "result.json", {"status": goal_status(normal_checks, trials),
               "window_seconds": window, "attack_checks": len(trials), "normal_checks": len(normal_checks),
               "inputs": {str(path): digest for path, digest in inputs.items()},
               "botnet_model_sha256": model_manifest["model_sha256"], "development_sha256": sha256(args.development),
               "script_sha256": sha256(__file__)})
    print(frame[["role", "capture", "variant", "normal", "fp", "attack", "tp", "recall"]].to_string(index=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coverage-run", "base-model", "training-run", "policy", "botnet-run", "development", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--chunksize", type=int, default=100000)
    args = parser.parse_args(argv)
    if min(args.jobs, args.chunksize) < 1:
        parser.error("Require positive resource limits")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
