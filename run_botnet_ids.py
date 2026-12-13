"""Оценить все пригодные потоки журнала Argus сохранённым детектором ботнетов."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from botnet_experiment import metric_row
from botnet_robust import EXTRA_FLOW, FLOW_FEATURES, earlier_peak
from train_models import RSSMonitor, read_json, sha256, write_json

COLUMNS = ("StartTime", "Dur", "Proto", "SrcAddr", "DstAddr", "Dport", "Dir", "State",
           "TotPkts", "TotBytes", "SrcBytes")
FEATURES = FLOW_FEATURES + EXTRA_FLOW


def features_and_times(chunk):
    numbers = ["Dur", "TotPkts", "TotBytes", "SrcBytes"]
    values = chunk[numbers].apply(pd.to_numeric, errors="coerce")
    timestamp = pd.to_datetime(chunk["StartTime"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    array = values.to_numpy(dtype=np.float64)
    valid = (timestamp.notna().to_numpy() & np.isfinite(array).all(axis=1)
             & (array >= 0).all(axis=1) & (array <= 1e15).all(axis=1)
             & chunk["SrcAddr"].notna().to_numpy() & chunk["DstAddr"].notna().to_numpy())
    completed = (timestamp.loc[valid] + pd.to_timedelta(values.loc[valid, "Dur"], unit="s",
                                                       errors="coerce")).dropna()
    frame = chunk.loc[completed.index]
    out = values.loc[completed.index].copy()
    protocol = frame["Proto"].astype("string").fillna("").str.lower()
    for name in ("tcp", "udp", "icmp"):
        out[f"proto_{name}"] = protocol.eq(name)
    out["proto_other"] = ~protocol.isin(("tcp", "udp", "icmp"))
    out["source_byte_fraction"] = np.clip(out["SrcBytes"] / np.maximum(1, out["TotBytes"]), 0, 1)
    out["mean_packet_bytes"] = out["TotBytes"] / np.maximum(1, out["TotPkts"])
    out["packet_rate"] = out["TotPkts"] / np.maximum(0.001, out["Dur"])
    out["byte_rate"] = out["TotBytes"] / np.maximum(0.001, out["Dur"])
    port = pd.to_numeric(frame["Dport"], errors="coerce").fillna(-1)
    transport = protocol.isin(("tcp", "udp"))
    out["dst_port_low"] = transport & port.between(0, 1023)
    out["dst_port_dynamic"] = transport & port.between(49152, 65535)
    out["dst_port_dns"] = transport & port.eq(53)
    out["dst_port_web"] = transport & port.isin((80, 443))
    out["dst_port_mail"] = transport & port.isin((25, 110, 143, 465, 587, 993, 995))
    out["two_way"] = frame["Dir"].astype("string").fillna("").str.strip().eq("<->")
    state = frame["State"].astype("string").fillna("").str.strip().str.upper()
    out["completed_state"] = state.isin(("CON", "FIN"))
    out["reset_state"] = state.str.contains("RST", regex=False)
    return out.astype("float32"), completed.to_numpy(dtype="datetime64[us]").view(np.int64), frame["SrcAddr"]


def contextualize(raw, times, senders, window_seconds):
    """Офлайн-оценка учитывает предыдущие оценки отправителя в порядке завершения потоков."""
    result = raw.copy()
    if not len(raw):
        return result
    order = np.lexsort((times, senders))
    grouped = senders[order]
    boundaries = np.r_[0, np.flatnonzero(grouped[1:] != grouped[:-1]) + 1, len(order)]
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        if end - begin > 1:
            index = order[begin:end]
            peak = earlier_peak(times[index], raw[index], window_seconds * 1_000_000)
            result[index] = np.maximum(raw[index], peak)
    return result


def replay(args):
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    config = read_json(args.policy)
    model_digest = sha256(args.model)
    if config["model_sha256"] != model_digest:
        raise ValueError("The selected policy refers to a different model")
    if config["kind"] != "all" or config["mode"] != "global" or len(set(config["thresholds"])) != 1:
        raise ValueError("Replay expects the saved global prior-peak policy")
    if not isinstance(config["window_seconds"], int) or config["window_seconds"] <= 0:
        raise ValueError("Window length must be a positive number of seconds")
    bundle = joblib.load(args.model)
    if tuple(bundle["features"]) != FEATURES:
        raise ValueError("Replay expects the saved per-flow feature schema")

    output.mkdir(parents=True, exist_ok=True)
    keys, starts, source_chunks, prediction_chunks = [], [], [], []
    sender_ids = {}
    source_rows = 0
    dtypes = {**dict.fromkeys(("Proto", "SrcAddr", "DstAddr", "Dir", "State"), "category"), "Dport": "string"}
    with RSSMonitor() as memory, threadpool_limits(limits=args.jobs):
        start = perf_counter()
        for chunk in pd.read_csv(args.input, usecols=COLUMNS, dtype=dtypes, chunksize=args.chunksize):
            source_rows += len(chunk)
            features, times, addresses = features_and_times(chunk)
            if features.empty:
                continue
            codes, unique = pd.factorize(addresses, sort=False)
            lookup = np.array([sender_ids.setdefault(str(address), len(sender_ids)) for address in unique],
                              dtype=np.int32)
            keys.append(features.index.to_numpy(dtype=np.int64))
            starts.append(times)
            source_chunks.append(lookup[codes])
            prediction_chunks.append(bundle["model"].predict_proba(features[bundle["features"]])[:, 1])
        if not keys:
            raise ValueError("The input contains no valid flows")
        row_index, times, sources, raw = map(np.concatenate, (keys, starts, source_chunks, prediction_chunks))
        parse_and_model_seconds = perf_counter() - start
        start_context = perf_counter()
        scores = contextualize(raw, times, sources, config["window_seconds"])
        context_seconds = perf_counter() - start_context
        threshold = config["thresholds"][0]
        alert = scores >= threshold
        selected = np.flatnonzero(alert)
        selected = selected[np.argsort(times[selected], kind="stable")]
        sender_names = np.asarray(list(sender_ids))
        pd.DataFrame({"row_index": row_index[selected], "flow_completed": times[selected].view("datetime64[us]"),
                      "source": sender_names[sources[selected]], "flow_score": raw[selected],
                      "context_score": scores[selected]}).to_csv(output / "alerts.csv", index=False)
        np.savez_compressed(output / "scores.npz", row_index=row_index, flow_score=raw, context_score=scores)
        total_seconds = perf_counter() - start
        summary = {"input": str(args.input.resolve()), "input_sha256": sha256(args.input),
                   "model_sha256": model_digest, "policy_sha256": sha256(args.policy),
                   "input_rows": source_rows, "scored_rows": len(row_index),
                   "invalid_rows": source_rows - len(row_index), "sender_count": len(sender_ids),
                   "alerts": int(alert.sum()), "alert_senders": int(np.unique(sources[alert]).size),
                   "jobs": args.jobs, "threshold": threshold, "window_seconds": config["window_seconds"],
                   "parse_and_model_seconds": parse_and_model_seconds, "context_seconds": context_seconds,
                   "replay_seconds_including_output": total_seconds,
                   "scored_flows_per_second_including_output": len(row_index) / total_seconds}
    summary.update(memory.results("replay"))
    write_json(output / "replay.json", summary)
    print(f"Scored {len(row_index):,}/{source_rows:,} flows; {alert.sum():,} alerts; "
          f"{total_seconds:.1f} s; peak {summary['replay_rss_peak_mib']:.1f} MiB", flush=True)


def audit(args):
    output = args.output_dir
    summary = read_json(output / "replay.json")
    if summary["input_sha256"] != sha256(args.input):
        raise ValueError("Audit input differs from the replay input; row positions may not align")
    with np.load(output / "scores.npz", allow_pickle=False) as saved:
        row_index = saved["row_index"]
        raw, scores = saved["flow_score"], saved["context_score"]
    all_labels = pd.read_csv(args.input, usecols=["Label"], dtype={"Label": "category"})["Label"]
    if len(all_labels) != summary["input_rows"] or len(row_index) != summary["scored_rows"]:
        raise ValueError("Replay and labels have inconsistent row counts")
    labels = all_labels.iloc[row_index].astype("string").fillna("").str.strip().str.lower().str.removeprefix("flow=")
    botnet = labels.str.match(r"^from-botnet(?:-|$)").to_numpy(dtype=bool)
    normal = labels.str.match(r"^from-normal(?:-|$)").to_numpy(dtype=bool)
    known = botnet | normal
    y = botnet[known].astype(np.int8)
    if len(np.unique(y)) != 2:
        raise ValueError("Audit requires known normal and Botnet rows")
    rows = [metric_row(name, "audit", args.input.name, y, values[known], summary["threshold"])
            for name, values in (("flow_only", raw), ("flow_with_context", scores))]
    pd.DataFrame(rows).to_csv(output / "known_metrics.csv", index=False)
    unknown_alerts = int(((scores >= summary["threshold"]) & ~known).sum())
    if summary["alerts"] != rows[-1]["detected"] + rows[-1]["false_alerts"] + unknown_alerts:
        raise RuntimeError("Counts disagree between replay and evaluation")
    background = labels.str.match(r"^(?:(?:from|to)-)?background").to_numpy(dtype=bool)
    label_group = np.select([botnet, normal, background,
                             labels.str.match(r"^to-botnet(?:-|$)").to_numpy(dtype=bool),
                             labels.str.match(r"^to-normal(?:-|$)").to_numpy(dtype=bool)],
                            ["from_botnet", "from_normal", "background", "to_botnet", "to_normal"], default="other")
    grouped = pd.DataFrame({"label_group": label_group, "alert": scores >= summary["threshold"]}).groupby(
        "label_group", sort=True)["alert"].agg(flows="size", alerts="sum").reset_index()
    grouped.to_csv(output / "alert_label_groups.csv", index=False)
    alert_rows = pd.read_csv(output / "alerts.csv", usecols=["flow_completed", "source"], dtype={"source": "category"})
    if len(alert_rows) != summary["alerts"]:
        raise ValueError("Alert count differs from alerts.csv")
    alert_rows["flow_completed"] = pd.to_datetime(alert_rows["flow_completed"], format="mixed")
    gaps = alert_rows.groupby("source", observed=True)["flow_completed"].diff()
    if (gaps < pd.Timedelta(0)).any():
        raise ValueError("Alerts are out of completion order")
    episodes = int((gaps.isna() | (gaps > pd.Timedelta(seconds=summary["window_seconds"]))).sum())
    write_json(output / "audit.json", {"known_rows": int(known.sum()), "without_evaluation_label": int((~known).sum()),
        "alerts_without_evaluation_label": unknown_alerts,
        "alert_share_without_evaluation_label": unknown_alerts / int((~known).sum()) if (~known).any() else 0,
        "episodes_if_grouped_by_sender_within_window": episodes,
        "known_metrics": rows})
    print(f"Audit: {rows[-1]['detected']:,}/{rows[-1]['botnet']:,} Botnet detected; "
          f"{rows[-1]['false_alerts']}/{rows[-1]['normal']:,} false alerts; "
          f"{unknown_alerts:,} alerts outside known labels", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "audit"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("runs/botnet_known_families/model.joblib"))
    parser.add_argument("--policy", type=Path, default=Path("runs/botnet_context_policy/frozen.json"))
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.chunksize < 1 or args.jobs < 1:
        parser.error("Require positive chunksize and jobs")
    action = replay if args.stage == "replay" else audit
    action(args)


if __name__ == "__main__":
    main()
