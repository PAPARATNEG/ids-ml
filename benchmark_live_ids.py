"""Сравнить обе конфигурации IDS при контролируемой подаче сохранённых захватов."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import psutil

from align_iot_labels import FLOW_HEADERS
from run_ids import CFM_BUILD, IDS_PATHS, PROJECT, RunError, capture_info, require_file, run_command
from run_stateful_cfm import FLOW_FILENAME, local_tools
from train_models import read_json, sha256, write_json


IDLE_SECONDS = 30
VARIANTS = ("general", "hybrid")
MIB = 1024 ** 2
LABEL_ENCODING = "utf-8-sig"


@dataclass(frozen=True)
class Case:
    name: str
    capture: str
    data_role: str
    packets: int
    fragment_packets: int
    interval_seconds: float
    labels: str | None = None
    attack: str | tuple[str, ...] | None = None
    reorder: bool = False


CASES = (
    Case("home_50k", "my_normal.pcapng", "домашний трафик без разметки", 50_000, 10_000, 0.50, reorder=True),
    Case("home_250k", "my_normal.pcapng", "домашний трафик без разметки", 250_000, 10_000, 0.50, reorder=True),
    Case("home_250k_fast", "my_normal.pcapng", "тот же домашний трафик", 250_000, 10_000, 0.10, reorder=True),
    Case("mqtt_slowit", "runs/ids_iot_protocols/mqtt_slow.pcap", "известный контроль MQTTset", 9_202, 2_500, 0.10,
         "runs/ids_iot_protocols/mqtt_slow_labelled.csv", "MQTT SlowITe"),
    Case("hcrl_http", "runs/ids_http_inputs/pcap/hcrl_http_4.pcap", "повторный контроль HCRL", 110_383, 10_000, 0.10,
         "runs/ids_http_inputs/hcrl_http_4_labelled.csv", "Mirai HTTP"),
    Case("iot23_benign", "runs/ids_http_inputs/pcap/iot23_fresh_benign.pcap", "отложенная нормальная запись IoT-23",
         119_638, 10_000, 0.10, "runs/ids_http_inputs/iot23_fresh_benign.csv"),
)

ATTACK_CASES = (
    Case("hcrl_telnet", "runs/ids_botnet_inputs/pcap/hcrl_telnet_5.pcap", "известный контроль HCRL",
         44_564, 5_000, 0.10, "runs/ids_botnet_inputs/hcrl_telnet_5_benchmark.csv", "Mirai Hostbruteforce"),
    Case("hcrl_ack", "runs/ids_botnet_inputs/pcap/hcrl_ack_2.pcap", "известный контроль HCRL",
         114_137, 10_000, 0.10, "runs/ids_botnet_inputs/hcrl_ack_2_packet.csv", "Mirai ACK"),
    Case("tii_syn", "runs/pcap_adaptation_inputs/pcap/mirai_ddos_syn.pcap", "известный контроль TII-SSRC-23",
         45_750, 5_000, 0.10, "runs/pcap_adaptation_inputs/mirai_ddos_syn.csv", "Botnet", reorder=True),
    Case("mqtt_malformed", "runs/ids_iot_protocols/mqtt_malformed.pcap", "регрессия MQTTset",
         10_924, 2_500, 0.10, "runs/ids_iot_protocols/mqtt_malformed_labelled.csv", "MQTT malformed data"),
    Case("modbus_cset", "runs/ids_iot_protocols/cset_send_a_fake_command_modbus_6RTU_with_operate.pcap", "регрессия CSET",
         11_166, 2_500, 0.10, "runs/ids_iot_protocols/cset_send_a_fake_command_modbus_6RTU_with_operate_labelled.csv",
         "Modbus command anomaly"),
    Case("edge_sql", "runs/ids_sql_injection_external/edge_sql.pcap", "регрессия Edge-IIoTset",
         51_228, 5_000, 0.10, "runs/ids_sql_injection_external/edge_sql_labelled.csv", "SQL Injection", reorder=True),
    Case("iot23_mirai_34", "runs/ids_botnet_inputs/pcap/iot23_mirai_34.pcap", "отдельная запись IoT-23 с разметкой Zeek",
         233_865, 10_000, 0.10, "runs/ids_botnet_inputs/iot23_mirai_34_labelled.csv",
         ("IoT-23 C&C", "IoT-23 DDoS", "IoT-23 Horizontal Port Scan")),
)
ALL_CASES = CASES + ATTACK_CASES


def frozen_files():
    paths = {name: PROJECT / path for name, path in IDS_PATHS.items()}
    files = [paths["base-model"], paths["base-model"].with_name("manifest.json"), paths["policy"], paths["web-followup"]]
    for name, artifact in (("coverage-run", "models/fold_0.joblib"), ("training-run", "http_models.joblib"),
                           ("botnet-run", "botnet_detector.joblib"), ("reuse", "iot_detectors.joblib")):
        files.extend((paths[name] / "manifest.json", paths[name] / artifact))
    return {path.relative_to(PROJECT).as_posix(): sha256(path) for path in files}


def prepare(case, tools, directory, logs):
    source = require_file(PROJECT / case.capture, "исходная запись")
    info = capture_info(source, tools.capinfos, logs / "source.log")
    limit = max(item.packets for item in ALL_CASES if item.capture == case.capture)
    if info.packets < limit or (case.labels and info.packets != limit):
        raise RunError(f"Количество пакетов в исходной записи {source.name} изменилось")
    current = source
    suffix = f".{info.format}"
    if info.packets > limit:
        current = directory / f"prefix{suffix}"
        run_command([tools.editcap, "-F", info.format, "-r", source, current, f"1-{limit}"],
                    logs / "prefix.log", "выбор первых пакетов")
    if case.reorder:
        ordered = directory / f"ordered{suffix}"
        reordercap = require_file(tools.editcap.with_name("reordercap.exe"), "reordercap")
        run_command([reordercap, current, ordered], logs / "reorder.log", "упорядочение пакетов по времени")
        current = ordered
    run_command([tools.editcap, "-F", info.format, "-c", str(case.fragment_packets), current, directory / f"part{suffix}"],
                logs / "split.log", "деление записи на фрагменты")
    fragments = sorted(directory.glob(f"part_*{suffix}"))
    if len(fragments) != ceil(limit / case.fragment_packets):
        raise RunError(f"Число подготовленных файлов для {source.name} расходится с ожидаемым")
    return fragments, {"source_sha256": sha256(source), "source_packets": info.packets, "prepared_packets": limit,
                       "fragment_sha256": {path.name: sha256(path) for path in fragments}}


def flow_keys(path, *, labeled=False):
    columns = [*FLOW_HEADERS, "Label"] if labeled else list(FLOW_HEADERS)
    frame = pd.read_csv(path, usecols=columns, encoding=LABEL_ENCODING,
                        dtype={name: "string" for name in ("Src IP", "Dst IP", "Timestamp")})
    frame["Timestamp"] = pd.to_datetime(frame.Timestamp, format="mixed", errors="coerce", utc=True)
    return frame


def unique_flows(frame):
    columns = list(FLOW_HEADERS)
    return frame.dropna(subset=columns).drop_duplicates(columns, keep=False)


def compare_labels(reference, flows, decisions, attack):
    attack_types = (attack,) if isinstance(attack, str) else attack or ()
    reference_counts = reference.Label.value_counts()
    known_attack = sum(int(reference_counts.get(label, 0)) for label in attack_types)
    known_benign = int(reference_counts.get("BENIGN", 0))
    if any(label not in reference_counts for label in attack_types) or not (known_attack or known_benign):
        raise RunError("В эталоне отсутствуют ожидаемые метки")
    output = unique_flows(flows.assign(row_index=flows.index))
    aligned = unique_flows(reference).merge(output, on=list(FLOW_HEADERS), validate="one_to_one")
    labeled = aligned.loc[aligned.Label.isin(("BENIGN", *attack_types))]
    alerted = decisions.detectors.notna() & decisions.detectors.ne("")
    outcomes = decisions[["row_index", "classified", "detectors"]].assign(alerted=alerted)
    labeled = labeled.merge(outcomes, on="row_index", validate="one_to_one")
    predicted = labeled.alerted
    classified = labeled.classified.eq(1)
    positive = labeled.Label.isin(attack_types)
    negative = labeled.Label.eq("BENIGN")
    tp, matched_attack = int((positive & predicted).sum()), int(positive.sum())
    fp, matched_benign = int((negative & predicted).sum()), int(negative.sum())
    scored_benign = int((negative & classified).sum())
    by_type = []
    for label in attack_types:
        rows = labeled.Label.eq(label)
        detected = rows & predicted
        matched, detected_count = int(rows.sum()), int(detected.sum())
        detectors = Counter(detector for names in labeled.loc[detected, "detectors"] for detector in names.split("|"))
        reference_count = int(reference_counts[label])
        by_type.append({"attack_type": label, "reference": reference_count, "matched": matched,
                        "matched_share": matched / reference_count, "tp": detected_count, "fn": matched - detected_count,
                        "unclassified": int((rows & ~classified).sum()), "recall": detected_count / matched if matched else None,
                        "detectors": json.dumps(detectors, sort_keys=True)})
    return {
        "reference_attack": known_attack, "matched_attack": matched_attack,
        "reference_benign": known_benign, "matched_benign": matched_benign,
        "unclassified_attack": int((positive & ~classified).sum()), "unclassified_benign": matched_benign - scored_benign,
        "tp": tp, "fn": matched_attack - tp, "fp": fp, "scored_benign": scored_benign,
        "recall": tp / matched_attack if matched_attack else None,
        "fpr": fp / scored_benign if scored_benign else None,
        "alerts_without_label": int(alerted.sum()) - tp - fp,
        "by_type": by_type,
    }


def percentile(series):
    values = series.dropna()
    return float(np.percentile(values, 95)) if len(values) else None


def summarize_trial(case, variant, number, directory, reference):
    status = read_json(directory / "live_report.json")
    performance = read_json(directory / "performance.json")["total"]
    fragments = pd.read_csv(directory / "fragments.csv")
    decisions = pd.read_csv(directory / "flow_decisions.csv")
    alerts = pd.read_csv(directory / "alerts.csv")
    if (status["status"] != "completed" or status["fragment_packets"] != case.packets
            or status["duplicates_skipped"] or status["packets_accepted"] + status["packets_discarded"] != case.packets
            or len(fragments) != ceil(case.packets / case.fragment_packets)
            or len(decisions) != status["flows_exported"] or len(alerts) != status["alerts"]
            or decisions.row_index.tolist() != list(range(len(decisions)))
            or int(decisions.classified.sum()) != status["flows_classified"]
            or not set(alerts.row_index).issubset(decisions.loc[decisions.classified.eq(1), "row_index"])
            or "java.exe" not in performance["cpu_seconds_by_executable"]):
        raise RunError(f"Счётчики или измерения прогона {directory.name} расходятся")
    active_seconds = float(fragments.processing_seconds.sum()) + status["finalization_seconds"]
    row = {
        "case": case.name, "variant": variant, "repeat": number, "source_role": case.data_role,
        "vertical_scan": status.get("vertical_scan", False),
        "packets": case.packets, "requested_pps": case.fragment_packets / case.interval_seconds,
        "interval_seconds": case.interval_seconds, "fragments": len(fragments), "directory": directory.name,
        "accepted_packets": status["packets_accepted"], "discarded_packets": status["packets_discarded"],
        "exported_flows": status["flows_exported"], "classified_flows": status["flows_classified"],
        "unclassified_flows": status["flows_skipped"], "alerts": len(alerts),
        "alerts_at_end": len(alerts) - status["alerts_before_end"],
        "wall_seconds": performance["wall_seconds"], "processing_window_seconds": status["processing_window_seconds"],
        "drain_seconds": status["drain_seconds"], "active_seconds": active_seconds,
        "classification_seconds": status["classification_seconds"],
        "processed_pps": case.packets / status["processing_window_seconds"], "active_pps": case.packets / active_seconds,
        "processed_flows_per_second": status["flows_classified"] / status["processing_window_seconds"],
        "peak_queue_fragments": status["peak_queue_depth"], "queue_p95_ms": percentile(fragments.queue_seconds * 1000),
        "decision_p95_ms": percentile(decisions.loc[decisions.classified.eq(1), "delay_ms"]),
        "alert_p95_ms": percentile(alerts.delay_ms), "cpu_seconds": performance["cpu_seconds"],
        "cpu_percent_of_host": performance["mean_cpu_percent_of_host"],
        "peak_rss_mib": performance["peak_rss_bytes"] / MIB, "rss_samples": performance["rss_samples"],
        "base_model_sha256": status["base_model_sha256"], "model_sha256": status["model_sha256"],
        "general_threshold": status["general_threshold"], "flow_csv_sha256": sha256(directory / FLOW_FILENAME),
    }
    if reference is not None:
        flows = flow_keys(directory / FLOW_FILENAME)
        if len(flows) != len(decisions):
            raise RunError(f"Список признаков расходится с журналом решений {directory}")
        row.update(compare_labels(reference, flows, decisions, case.attack))
    return row


MEDIAN_FIELDS = ("wall_seconds", "processing_window_seconds", "drain_seconds", "active_seconds", "classification_seconds",
                 "processed_pps", "active_pps", "processed_flows_per_second", "peak_queue_fragments", "queue_p95_ms",
                 "decision_p95_ms", "alert_p95_ms", "cpu_seconds", "cpu_percent_of_host", "peak_rss_mib")


def summarize(trials):
    groups = {}
    for trial in trials:
        groups.setdefault((trial["case"], trial["variant"]), []).append(trial)
    summaries = []
    for group in groups.values():
        row = {key: value for key, value in group[0].items() if key not in (*MEDIAN_FIELDS, "repeat", "directory", "rss_samples")}
        if any(any(trial[key] != value for key, value in row.items()) for trial in group[1:]):
            raise RunError(f"Повторы {row['case']}, {row['variant']} дали разные счётчики или результаты обнаружения")
        row["repeats"] = len(group)
        for key in MEDIAN_FIELDS:
            values = [trial[key] for trial in group if trial[key] is not None]
            row[key] = median(values) if values else None
        row["processed_pps_min"] = min(trial["processed_pps"] for trial in group)
        row["processed_pps_max"] = max(trial["processed_pps"] for trial in group)
        summaries.append(row)
    return summaries


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding=LABEL_ENCODING, newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    tools = local_tools()
    cases = (ATTACK_CASES if args.attack_suite else CASES) if args.case is None else [
        case for case in ALL_CASES if case.name in args.case]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen = frozen_files()
    manifest = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
        "physical_cpus": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
        "host_ram_bytes": psutil.virtual_memory().total, "cfm_build": CFM_BUILD,
        "jobs": args.jobs, "idle_timeout_seconds": IDLE_SECONDS, "repeats": args.repeats,
        "hybrid_vertical_scan": args.vertical_scan,
        "frozen_artifacts": frozen, "sources": {}, "cases": [case.name for case in cases],
    }
    manifest_path = output / "benchmark.json"
    write_json(manifest_path, manifest)
    trials = []
    quality = {}
    try:
        with TemporaryDirectory(prefix="inputs_", dir=output) as temp:
            sources = {}
            for case in cases:
                if case.capture not in sources:
                    directory, logs = Path(temp, case.name), output / "preparation" / case.name
                    directory.mkdir()
                    logs.mkdir(parents=True)
                    sources[case.capture], manifest["sources"][case.capture] = prepare(case, tools, directory, logs)
                    if case.labels:
                        manifest["sources"][case.capture].update(labels=case.labels, labels_sha256=sha256(PROJECT / case.labels))
                    write_json(manifest_path, manifest)
                parts = sources[case.capture][:ceil(case.packets / case.fragment_packets)]
                reference = flow_keys(PROJECT / case.labels, labeled=True) if case.labels else None
                for number in range(1, args.repeats + 1):
                    for variant in VARIANTS if number % 2 else VARIANTS[::-1]:
                        directory = output / f"{case.name}_{variant}_{number:02d}"
                        log = directory.with_suffix(".log")
                        vertical_scan = variant == "hybrid" and args.vertical_scan
                        command = [sys.executable, "-B", PROJECT / "run_live_ids.py", "--output", directory,
                                   "--variant", variant, "--jobs", str(args.jobs), "--measure",
                                   "--vertical-scan" if vertical_scan else "--no-vertical-scan",
                                   "--idle-timeout-seconds", str(IDLE_SECONDS), "--replay-interval-seconds",
                                   str(case.interval_seconds), "--replay", *parts]
                        run_command(command, log, f"{case.name}, {variant}, повтор {number}")
                        trial = summarize_trial(case, variant, number, directory, reference)
                        if trial["vertical_scan"] != vertical_scan:
                            raise RunError(f"Конфигурация детектора расходится с параметрами прогона {directory.name}")
                        for item in trial.pop("by_type", ()):
                            key = (case.name, variant, item["attack_type"])
                            row = {"case": case.name, "variant": variant, "source_role": case.data_role, **item}
                            if quality.setdefault(key, row) != row:
                                raise RunError(f"Обнаружение {item['attack_type']} различается между повторами {directory.name}")
                        trials.append(trial)
                        write_rows(output / "trials.csv", trials)
                        print(f"{case.name} · {variant} · {number}/{args.repeats} · {trial['processed_pps']:,.0f} пакетов/с, "
                              f"{trial['alerts']:,} тревог", flush=True)
        if frozen_files() != frozen or len({(row["base_model_sha256"], row["general_threshold"]) for row in trials}) != 1:
            raise RunError("Модель, порог или контрольные суммы между сравниваемыми конфигурациями расходятся")
        for case in cases:
            if len({row["flow_csv_sha256"] for row in trials if row["case"] == case.name}) != 1:
                raise RunError(f"Варианты получили разные CSV признаков в сценарии {case.name}")
        write_rows(output / "summary.csv", summarize(trials))
        if quality:
            write_rows(output / "metrics_by_type.csv", list(quality.values()))
        manifest.update(status="completed", completed_trials=len(trials), finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error),
                        completed_trials=len(trials))
        raise
    finally:
        write_json(manifest_path, manifest)
    return manifest_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Нагрузочное сравнение IDS на сохранённых записях проекта")
    parser.add_argument("--output", required=True, type=Path, help="Новый каталог результатов")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", choices=[case.name for case in ALL_CASES],
                           help="Отдельный сценарий, параметр можно повторять")
    selection.add_argument("--attack-suite", action="store_true", help="Дополнительные офлайн-прогоны по типам атак")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--vertical-scan", action=argparse.BooleanOptionalAction, default=True,
                        help="Включить детектор в hybrid. Для сравнения с прежними прогонами используйте --no-vertical-scan.")
    args = parser.parse_args(argv)
    if min(args.jobs, args.repeats) < 1:
        parser.error("Число повторов и число потоков CPU должны быть положительными")
    try:
        print(run(args))
    except KeyboardInterrupt:
        print("Испытание остановлено. Выполненные прогоны сохранены.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RunError, subprocess.SubprocessError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
