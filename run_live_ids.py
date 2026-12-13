"""Захватывать или воспроизводить закрытые фрагменты и оценивать завершённые потоки."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from contextlib import closing, contextmanager, nullcontext
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import io
import json
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter, sleep, time_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ids_capture import Fragment, capture_fragments
from ids_flow_rules import completion_times
from ids_live_inference import ENDPOINTS, GeneralIDS, LiveIDS
from ids_live_spool import queued_fragments, session_metadata
from ids_performance import RunProfiler
from run_ids import PROJECT, RunError, capture_info, check_input, log_tail, prepare_pcap, require_file, run_command
from run_stateful_cfm import FLOW_FILENAME, build_worker, local_tools
from train_models import sha256


ALERT_COLUMNS = ("capture", "row_index", *ENDPOINTS, "detectors", "decision_utc", "delay_ms")
DECISION_COLUMNS = ("row_index", "fragment", "classified", "detectors", "decision_utc", "delay_ms")
FRAGMENT_COLUMNS = ("fragment", "packets", "accepted", "discarded", "flows", "classified", "alerts",
                    "history_rows_before", "queue_seconds", "processing_seconds", "through_us", "reordered")
FLOW_NOTICE = re.compile(r"PACKETS (part_\d+\.pcap) accepted=(\d+) discarded=(\d+)")
WORKER_TIMEOUT_SECONDS = 120


def append_csv(path, columns, rows, mode="a"):
    with path.open(mode, newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if mode == "w":
            writer.writerow(columns)
        writer.writerows(rows)


def write_status(directory, status):
    pending = directory / "live_report.tmp"
    pending.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(directory / "live_report.json")


def paced_fragments(paths, interval_seconds, stats):
    start = perf_counter()
    releases = [start + index * interval_seconds for index in range(len(paths))]
    for index, (path, ready_at) in enumerate(zip(paths, releases)):
        remaining = ready_at - perf_counter()
        if remaining > 0:
            sleep(remaining)
        backlog = max(1, bisect_right(releases, perf_counter()) - index)
        stats["peak_queue_depth"] = max(stats["peak_queue_depth"], backlog)
        yield Fragment(path, ready_at)


@contextmanager
def worker_session(command, env, log):
    notices = Queue()

    def collect(stdout, stream):
        try:
            for line in stdout:
                stream.write(line)
                if line.startswith(("PACKETS ", "FRAGMENT ", "ADVANCED ", "END ")):
                    notices.put(line.strip())
        finally:
            stream.flush()
            notices.put(None)

    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
            command, cwd=PROJECT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) as process:
        reader = Thread(target=collect, args=(process.stdout, stream), daemon=True)
        reader.start()

        def notice():
            try:
                line = notices.get(timeout=WORKER_TIMEOUT_SECONDS)
            except Empty as error:
                raise RunError(f"CICFlowMeter не ответил вовремя. См. {log}") from error
            if line is None:
                raise RunError(f"CICFlowMeter прекратил обработку. См. {log}")
            return line

        try:
            yield process, notice
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join()


def send(process, request):
    try:
        process.stdin.write(f"{request}\n")
        process.stdin.flush()
    except OSError as error:
        raise RunError("Не удалось передать данные CICFlowMeter. См. logs/cicflowmeter.log.") from error


def capture_span(pcap, capinfos, logs, *, execute=subprocess.run):
    log = logs / "capture_time.log"
    run_command([capinfos, "-a", "-e", "-S", "-o", "-T", "-r", pcap], log, "метки времени записи", execute=execute)
    for line in reversed(log_tail(log).splitlines()):
        fields = line.rsplit("\t", 3)
        if len(fields) != 4 or fields[3] not in ("True", "False"):
            continue
        try:
            start, end = (int(Decimal(value) * 1_000_000) for value in fields[1:3])
        except (InvalidOperation, ValueError, OverflowError):
            continue
        if 0 <= start <= end:
            return start, end, fields[3] == "True"
    raise RunError(f"Не удалось подтвердить метки времени и порядок пакетов. См. {log}")


def order_fragment(pcap, source, previous_end, tools, logs, *, execute=subprocess.run):
    start, end, ordered = capture_span(pcap, tools.capinfos, logs, execute=execute)
    if previous_end is not None and start < previous_end:
        raise RunError(f"Время пакетов в {source.name} пересекается с предыдущим фрагментом. "
                       f"Начало {start} мкс, предыдущая граница {previous_end} мкс. См. {logs}")
    if not ordered:
        reordercap = require_file(tools.editcap.with_name(f"reordercap{tools.editcap.suffix}"), "reordercap")
        sorted_pcap = pcap.with_suffix(".sorted.pcap")
        run_command([reordercap, pcap, sorted_pcap], logs / "reordercap.log", "сортировка пакетов", execute=execute)
        sorted_pcap.replace(pcap)
    return end, not ordered


class FlowJournal:
    def __init__(self, source, output, ids, live):
        self.source = source
        self.output = output
        self.ids = ids
        self.live = live
        self.offset = 0
        self.header = b""
        self.rows = 0
        self.classified = 0
        self.alerts = 0
        self.classification_seconds = 0.0
        self.max_decision_delay_ms = None
        self.max_alert_delay_ms = None
        append_csv(output / "alerts.csv", ALERT_COLUMNS, (), "w")
        append_csv(output / "flow_decisions.csv", DECISION_COLUMNS, (), "w")
        append_csv(output / "fragments.csv", FRAGMENT_COLUMNS, (), "w")

    def consume(self, fragment, ready_at=None):
        if not self.source.is_file():
            return 0, 0, 0
        with self.source.open("rb") as stream:
            if stream.seek(0, os.SEEK_END) < self.offset:
                raise RunError("CSV потоков CICFlowMeter был обрезан во время сеанса.")
            stream.seek(self.offset)
            first = self.offset == 0
            if first:
                self.header = stream.readline()
            data = stream.read()
            end = stream.tell()
        if ((first and not self.header.endswith(b"\n")) or (data and not data.endswith(b"\n"))):
            raise RunError("CICFlowMeter подтвердил неполную строку CSV.")
        if not data:
            if first:
                (self.output / FLOW_FILENAME).write_bytes(self.header)
                self.offset = end
            return 0, 0, 0

        frame = pd.read_csv(io.BytesIO(self.header + data), usecols=self.ids.columns, low_memory=False,
                            dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
        classify_started = perf_counter()
        decisions = self.ids.classify(frame)
        decided_at = perf_counter()
        self.classification_seconds += decided_at - classify_started
        replay_delay = round((decided_at - ready_at) * 1000, 3) if not self.live and ready_at is not None else None
        now = time_ns() // 1000
        decision_time = datetime.fromtimestamp(now / 1_000_000, timezone.utc).isoformat()
        detectors = list(decisions.detectors)
        fired = np.stack(list(decisions.detectors.values()), axis=1)
        completed, valid = completion_times(frame)
        outcome, alerts = [], []
        for index, (endpoints, scored) in enumerate(zip(frame[list(ENDPOINTS)].itertuples(index=False, name=None),
                                                        decisions.available)):
            active = "|".join(name for name, flag in zip(detectors, fired[index]) if flag) if scored else ""
            delay = None
            if scored:
                delay = round((now - completed[index]) / 1000, 3) if self.live and valid[index] else replay_delay
            if delay is not None and delay >= 0:
                self.max_decision_delay_ms = max(self.max_decision_delay_ms or 0, delay)
                if active:
                    self.max_alert_delay_ms = max(self.max_alert_delay_ms or 0, delay)
            else:
                delay = None
            row = self.rows + index
            outcome.append((row, fragment, int(scored), active, decision_time, delay))
            if active:
                alerts.append((fragment, row, *endpoints, active, decision_time, delay))

        # Публикуем только данные, подтверждённые Java и успешно обработанные моделью.
        with (self.output / FLOW_FILENAME).open("wb" if first else "ab") as stream:
            if first:
                stream.write(self.header)
            stream.write(data)
        append_csv(self.output / "flow_decisions.csv", DECISION_COLUMNS, outcome)
        append_csv(self.output / "alerts.csv", ALERT_COLUMNS, alerts)
        self.offset = end
        scored = int(decisions.available.sum())
        self.rows += len(frame)
        self.classified += scored
        self.alerts += len(alerts)
        return len(frame), scored, len(alerts)


def process_fragments(fragments, tools, work, mapped, process, notice, journal, status, idle_seconds, *,
                      execute=subprocess.run):
    seen = set()
    digests = set()
    through_us = None
    first_ready_at = last_ready_at = None
    for fragment in fragments:
        started = perf_counter()
        if fragment.ready_at is not None:
            if first_ready_at is None:
                first_ready_at = fragment.ready_at
            last_ready_at = fragment.ready_at
        source = fragment.path.resolve()
        if source in seen:
            status["duplicates_skipped"] += 1
            continue
        seen.add(source)
        check_input(source)
        number = status["fragments_processed"] + 1
        logs = journal.output / "logs" / f"part_{number:03d}"
        logs.mkdir(exist_ok=True)
        capture = capture_info(source, tools.capinfos, logs / "capture.log", execute=execute)
        status["fragment_packets"] += capture.packets
        digest = sha256(source)
        if capture.packets and digest in digests:
            status["duplicates_skipped"] += 1
            status["duplicate_packets_skipped"] += capture.packets
            continue
        digests.add(digest)
        prepared = work / f"part_{number:03d}.pcap"
        prepare_pcap(source, capture, prepared, tools, logs, execute=execute)
        reordered = False
        if capture.packets and idle_seconds:
            through_us, reordered = order_fragment(prepared, source, through_us, tools, logs, execute=execute)
        send(process, mapped / prepared.name)
        packets = FLOW_NOTICE.fullmatch(notice())
        if (packets is None or packets[1] != prepared.name or int(packets[2]) + int(packets[3]) != capture.packets
                or notice() != f"FRAGMENT {prepared.name} packets={capture.packets}"):
            raise RunError("Счётчик пакетов CICFlowMeter расходится с фрагментом. См. logs/cicflowmeter.log.")
        if capture.packets and idle_seconds:
            send(process, f"ADVANCE {through_us}")
            if not notice().startswith(f"ADVANCED time_us={through_us} expired_flows="):
                raise RunError("CICFlowMeter не подтвердил границу захвата. См. logs/cicflowmeter.log.")

        name = source.name
        history_before = len(journal.ids.frame)
        exported, scored, alerts = journal.consume(name, fragment.ready_at)
        journal.ids.retain_history(through_us, idle_seconds)
        status["peak_history_rows"] = max(status["peak_history_rows"], len(journal.ids.frame))
        accepted, discarded = int(packets[2]), int(packets[3])
        wait = round(started - fragment.ready_at, 6) if fragment.ready_at is not None else None
        elapsed = round(perf_counter() - started, 6)
        append_csv(journal.output / "fragments.csv", FRAGMENT_COLUMNS,
                   [(name, capture.packets, accepted, discarded, exported, scored, alerts,
                     history_before, wait, elapsed, through_us, int(reordered))])
        status["fragments_processed"] += 1
        status["fragments_reordered"] += reordered
        status["packets_accepted"] += accepted
        status["packets_discarded"] += discarded
        status["flows_before_end"] = journal.rows
        status["alerts_before_end"] = journal.alerts
        print(f"{name} · пакетов {capture.packets:,}, новых потоков {exported:,}, тревог {alerts:,}", flush=True)
        prepared.unlink()
    if not status["fragments_processed"] and status.get("producer_error"):
        raise RunError(status["producer_error"])
    if not status["fragments_processed"] and status.get("producer_status") != "interrupted":
        raise RunError("Сеанс не получил ни одного закрытого фрагмента.")
    flush_started = perf_counter()
    process.stdin.close()
    if not re.fullmatch(r"END remaining_flows=\d+", notice()) or process.wait(timeout=10):
        raise RunError("CICFlowMeter не подтвердил завершение сеанса. См. logs/cicflowmeter.log.")
    journal.consume("end_of_session", last_ready_at)
    finished = perf_counter()
    status["finalization_seconds"] = finished - flush_started
    if first_ready_at is not None:
        status.update(processing_window_seconds=finished - first_ready_at,
                      drain_seconds=finished - last_ready_at)
    status["peak_history_rows"] = max(status["peak_history_rows"], len(journal.ids.frame))


def run(args):
    tools = local_tools()
    spool = getattr(args, "spool", None)
    if spool is None:
        metadata = {}
    else:
        metadata = session_metadata(spool)
    source = metadata.get("source", "live" if args.interface else "replay")
    live = source == "live"
    vertical_scan = getattr(args, "vertical_scan", False)
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RunError(f"Каталог результата уже существует. Укажите новый путь вместо {output}") from error
    (output / "logs").mkdir()
    started = perf_counter()
    status = {
        "status": "running", "interface": metadata.get("interface", args.interface), "source": source,
        "variant": args.variant, "vertical_scan": vertical_scan, "replay_interval_seconds": args.replay_interval_seconds,
        "delay_basis": ("last_packet" if live else
                        "scheduled_fragment_ready" if spool or args.replay_interval_seconds is not None else None),
        "idle_timeout_seconds": args.idle_timeout_seconds, "jobs": args.jobs, "max_context_rows": args.max_context_rows,
        "fragments_processed": 0, "fragments_reordered": 0, "fragment_packets": 0, "duplicates_skipped": 0,
        "duplicate_packets_skipped": 0,
        "packets_accepted": 0, "packets_discarded": 0, "peak_queue_depth": 0, "peak_history_rows": 0,
        "flows_before_end": 0, "alerts_before_end": 0,
        "capture": {"packets_written": None, "packets_dropped": None},
    }
    if args.interface:
        status["capture"].update(fragment_seconds=args.fragment_seconds, duration_limit_seconds=args.duration_seconds,
                                 max_fragments=args.max_fragments, filter=args.capture_filter)
    if spool is not None:
        status["capture"].update(metadata.get("capture", {}))
        status["input_transport"] = "closed_fragment_queue"
    write_status(output, status)
    journal = None
    profiler = RunProfiler() if args.measure else None
    execute = profiler.run_process if profiler is not None else subprocess.run
    try:
        with profiler if profiler is not None else nullcontext():
            ids = (GeneralIDS(args.max_context_rows) if args.variant == "general"
                   else LiveIDS(args.modbus_clients, args.max_context_rows, vertical_scan=vertical_scan))
            status.update(model_sha256=ids.model_sha256, base_model_sha256=ids.base_model_sha256,
                          general_threshold=ids.general_threshold, history_seconds=ids.history_seconds)
            if args.interface:
                dumpcap = require_file(tools.capinfos.with_name("dumpcap.exe"), "dumpcap")
                fragments = capture_fragments(args, dumpcap, output, status)
            elif spool is not None:
                fragments = queued_fragments(spool, status, args.spool_timeout_seconds)
            elif args.replay_interval_seconds is not None:
                fragments = paced_fragments(args.replay, args.replay_interval_seconds, status)
            else:
                fragments = (Fragment(path) for path in args.replay)
            temp_root = output if os.name == "nt" else None
            with TemporaryDirectory(prefix="work_", dir=temp_root) as temp, threadpool_limits(limits=args.jobs):
                work = Path(temp).resolve()
                journal = FlowJournal(work / "out" / FLOW_FILENAME, output, ids, live)
                with build_worker(work, tools, output / "logs/javac.log", idle_timeout_seconds=args.idle_timeout_seconds,
                                  execute=execute) as (command, mapped, env):
                    with worker_session(command, env, output / "logs/cicflowmeter.log") as (process, notice), closing(fragments):
                        process_fragments(fragments, tools, work, mapped, process, notice, journal, status,
                                          args.idle_timeout_seconds, execute=execute)
            written = status["capture"]["packets_written"]
            if written is not None and written != status["fragment_packets"]:
                raise RunError("Число пакетов dumpcap расходится с суммой пакетов в закрытых фрагментах.")
            if status.get("producer_status") == "failed":
                raise RunError(status["producer_error"])
        status["status"] = "interrupted" if status.get("producer_status") == "interrupted" else "completed"
    except KeyboardInterrupt:
        status["status"] = "interrupted"
        raise
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        if journal is not None:
            status.update(flows_exported=journal.rows, flows_classified=journal.classified,
                          flows_skipped=journal.rows - journal.classified, alerts=journal.alerts,
                          classification_seconds=journal.classification_seconds,
                          max_decision_delay_ms=journal.max_decision_delay_ms, max_alert_delay_ms=journal.max_alert_delay_ms)
        status["elapsed_seconds"] = perf_counter() - started
        write_status(output, status)
        if profiler is not None:
            (output / "performance.json").write_text(json.dumps(profiler.report(), indent=2) + "\n", encoding="utf-8")
    return output / "live_report.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Анализ сетевого трафика или закрытых фрагментов в порядке захвата.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--interface", help="Номер локального интерфейса из dumpcap -D")
    source.add_argument("--replay", nargs="+", type=Path, help="Закрытые PCAP или PCAPNG в порядке захвата")
    source.add_argument("--spool", type=Path, help="Очередь уже закрытых фрагментов от процесса Windows")
    parser.add_argument("--output", required=True, type=Path, help="Новый каталог результатов")
    parser.add_argument("--fragment-seconds", type=int, default=30)
    parser.add_argument("--duration-seconds", type=int, default=120)
    parser.add_argument("--max-fragments", type=int, default=8)
    parser.add_argument("--capture-filter", help="Фильтр захвата BPF для dumpcap в режиме --interface")
    parser.add_argument("--idle-timeout-seconds", type=int, default=30)
    parser.add_argument("--max-context-rows", type=int, default=50_000)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--modbus-clients", type=Path)
    parser.add_argument("--variant", choices=("hybrid", "general"), default="hybrid",
                        help="Полная IDS или одна сохранённая модель LightGBM")
    parser.add_argument("--vertical-scan", action=argparse.BooleanOptionalAction,
                        help="Проверка вертикального сканирования. По умолчанию включена в hybrid.")
    parser.add_argument("--replay-interval-seconds", type=float,
                        help="Интервал подачи закрытых фрагментов при --replay")
    parser.add_argument("--spool-timeout-seconds", type=int, default=180,
                        help="Максимальное ожидание очередного события при --spool")
    parser.add_argument("--measure", action="store_true", help="Сохранить время, CPU и RAM дерева процессов")
    args = parser.parse_args(argv)
    if args.interface is not None and not re.fullmatch(r"[1-9][0-9]*", args.interface):
        parser.error("--interface принимает номер локального интерфейса из dumpcap -D")
    if args.interface is not None and os.name != "nt":
        parser.error("В Linux используйте --spool для обработки фрагментов захвата Windows.")
    if args.capture_filter is not None and args.interface is None:
        parser.error("Для --capture-filter нужен --interface")
    interval = args.replay_interval_seconds
    if interval is not None and (args.replay is None or not isfinite(interval) or interval < 0):
        parser.error("Для --replay-interval-seconds нужны --replay и конечный неотрицательный интервал")
    if args.variant == "general" and args.modbus_clients is not None:
        parser.error("Профиль Modbus используется в конфигурации hybrid")
    if args.variant == "general" and args.vertical_scan:
        parser.error("--vertical-scan используется в конфигурации hybrid")
    if args.vertical_scan is None:
        args.vertical_scan = args.variant == "hybrid"
    if min(args.fragment_seconds, args.duration_seconds, args.max_fragments,
           args.idle_timeout_seconds, args.max_context_rows, args.jobs, args.spool_timeout_seconds) < 1:
        parser.error("Длительности, число фрагментов, потоков истории и потоков CPU должны быть положительными")
    try:
        print(run(args))
    except KeyboardInterrupt:
        print("Сеанс остановлен. Уже записанные результаты сохранены.", file=sys.stderr)
        return 130
    except (OSError, RunError, ValueError, KeyError, struct.error, subprocess.SubprocessError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
