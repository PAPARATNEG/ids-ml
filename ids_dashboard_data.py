"""Читать снимки локальных прогонов IDS во время записи их журналов."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path


FILES = ("live_report.json", "coverage.json", "performance.json",
         "fragments.csv", "flow_decisions.csv", "alerts.csv")
STATUSES = ("running", "completed", "failed", "interrupted")


@dataclass(frozen=True)
class Run:
    directory: Path
    files: dict[str, Path]
    key: str
    label: str
    source: str
    status: str
    updated: float
    report: dict
    coverage: dict

    def public(self):
        return {"id": self.key, "name": self.directory.name, "label": self.label, "source": self.source,
                "status": self.status, "updated_utc": datetime.fromtimestamp(self.updated, timezone.utc).isoformat()}


def read_object(path):
    if path is not None:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}
        if isinstance(data, dict):
            return data
    return {}


def csv_rows(path, size):
    with path.open("rb") as file:
        def lines():
            remaining = size
            while remaining and (line := file.readline(remaining)).endswith(b"\n"):
                encoding = "utf-8-sig" if remaining == size else "utf-8"
                remaining -= len(line)
                yield line.decode(encoding, errors="replace")

        yield from csv.DictReader(lines())


@lru_cache(maxsize=6)
def csv_snapshot(path, size, modified_ns):
    return tuple(csv_rows(path, size))


def read_snapshot(run, name, reader):
    path = run.files.get(name)
    if path is not None:
        try:
            metadata = path.stat()
            return reader(path, metadata.st_size, metadata.st_mtime_ns)
        except (OSError, csv.Error):
            pass
    return None


def number(*values, integer=True):
    convert = int if integer else float
    for value in values:
        try:
            result = convert(value)
            if result >= 0 and math.isfinite(result):
                return result
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def total(entries, field):
    return sum(number(row.get(field)) or 0 for row in entries)


def maximum(entries, field):
    values = (number(row.get(field), integer=False) for row in entries)
    return max((value for value in values if value is not None), default=None)


def parse_time(value):
    if value:
        try:
            stamp = datetime.fromisoformat(value)
            return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def from_capture_time(value):
    micros = number(value)
    if micros is not None:
        try:
            return datetime.fromtimestamp(micros / 1_000_000, timezone.utc).isoformat()
        except (ValueError, OverflowError, OSError):
            pass
    return None


@lru_cache(maxsize=1)
def alert_snapshot(path, size, modified_ns):
    result = []
    detector_names = set()
    by_minute = Counter()
    for row in csv_rows(path, size):
        start = parse_time(row.get("Timestamp"))
        decision = parse_time(row.get("decision_utc"))
        stamp = decision or start
        if stamp is not None:
            by_minute[stamp.replace(second=0, microsecond=0).isoformat()] += 1
        detectors = [name for name in (row.get("detectors") or "").split("|") if name]
        detector_names.update(detectors)
        result.append({
            "row_index": number(row.get("row_index")), "fragment": row.get("capture"),
            "started_utc": start.isoformat() if start else None,
            "decision_utc": decision.isoformat() if decision else None,
            "src_ip": row.get("Src IP") or "", "src_port": number(row.get("Src Port")),
            "dst_ip": row.get("Dst IP") or "", "dst_port": number(row.get("Dst Port")),
            "protocol": number(row.get("Protocol")),
            "detectors": detectors,
            "delay_ms": number(row.get("delay_ms"), integer=False),
        })
    result.sort(key=lambda row: (row["decision_utc"] or row["started_utc"] or "", row["row_index"] or 0),
                reverse=True)
    points = [{"label": "Минута", "time_utc": stamp, "classified": None, "alerts": count}
              for stamp, count in sorted(by_minute.items())[-80:]]
    return result, sorted(detector_names), {"axis": "minutes", "points": points, "total": len(by_minute)}


@lru_cache(maxsize=6)
def decision_snapshot(path, size, modified_ns):
    exported = classified = final = final_classified = final_alerts = 0
    max_delay_ms = None
    for row in csv_rows(path, size):
        exported += 1
        scored = row.get("classified") == "1"
        classified += scored
        if scored and (delay := number(row.get("delay_ms"), integer=False)) is not None:
            max_delay_ms = max(max_delay_ms or 0, delay)
        if row.get("fragment") == "end_of_session":
            final += 1
            final_classified += scored
            final_alerts += bool(row.get("detectors"))
    return {"exported": exported, "classified": classified, "max_delay_ms": max_delay_ms,
            "final": final, "final_classified": final_classified, "final_alerts": final_alerts}


def activity_for(fragments, decisions, minutes):
    series = [{"label": f"Фрагмент {index}", "time_utc": from_capture_time(row.get("through_us")),
               "classified": number(row.get("classified")), "alerts": number(row.get("alerts"))}
              for index, row in enumerate(fragments or (), 1)]
    if fragments or decisions.get("final"):
        if decisions.get("final"):
            series.append({"label": "Конец сеанса", "time_utc": None, "classified": decisions["final_classified"],
                           "alerts": decisions["final_alerts"]})
        return {"axis": "fragments", "points": series[-80:], "total": len(series)}
    return minutes


def summary_for(run, fragments, decisions, alerts):
    report, coverage = run.report, run.coverage
    counts = report.get("counts")
    counts = counts if isinstance(counts, dict) else {}
    capture = report.get("capture")
    capture = capture if isinstance(capture, dict) else {}
    running = run.status == "running"

    def progress(journal, saved):
        return number(journal, saved) if running else number(saved, journal)

    elapsed = report.get("elapsed_seconds")
    if run.source == "offline":
        runtime = report.get("total")
        elapsed = runtime.get("wall_seconds") if isinstance(runtime, dict) else None
    exported = progress(decisions.get("exported"), number(report.get("flows_exported"), counts.get("flows_exported"),
                                                          coverage.get("flows_exported")))
    classified = progress(decisions.get("classified"), number(report.get("flows_classified"),
                                                              counts.get("flows_classified"), coverage.get("flows_classified")))
    skipped = progress(exported - classified if exported is not None and classified is not None else None,
                       number(report.get("flows_skipped"), counts.get("flows_skipped"), coverage.get("flows_skipped")))
    return {
        "packets": progress(total(fragments, "packets") if fragments is not None else None,
                            number(capture.get("packets_written"), report.get("fragment_packets"),
                                   counts.get("packets_recorded"), coverage.get("packets_recorded"))),
        "packets_dropped": number(capture.get("packets_dropped")),
        "packets_discarded": progress(total(fragments, "discarded") if fragments is not None else None,
                                      number(report.get("packets_discarded"), counts.get("packets_discarded"),
                                             coverage.get("packets_discarded"))),
        "flows": exported, "classified": classified, "skipped": skipped,
        "alerts": number(len(alerts) if "alerts.csv" in run.files else None,
                         report.get("alerts"), counts.get("alerts"), coverage.get("alerts")),
        "fragments": progress(len(fragments) if fragments is not None else None, report.get("fragments_processed")),
        "max_delay_ms": (decisions.get("max_delay_ms") if decisions else
                         number(report.get("max_decision_delay_ms"), integer=False)),
        "delay_basis": report.get("delay_basis", "last_packet" if run.source == "live" else None),
        "max_queue_seconds": maximum(fragments or (), "queue_seconds"),
        "max_processing_seconds": maximum(fragments or (), "processing_seconds"),
        "elapsed_seconds": number(elapsed, integer=False),
        "interface": report.get("interface"), "error": report.get("error"),
    }


class RunStore:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def discover(self):
        runs = []
        seen = set()
        for folder, directories, filenames in os.walk(self.root, followlinks=False):
            try:
                directory = Path(folder).resolve()
            except (OSError, RuntimeError):
                directories[:] = []
                continue
            if not directory.is_relative_to(self.root) or directory in seen:
                directories[:] = []
                continue
            seen.add(directory)
            directories[:] = [name for name in directories if name not in ("logs", "flows", "pcap", "classes")
                              and not name.startswith("work_")]
            names = set(filenames)
            live = "live_report.json" in names
            offline = "technical_report.md" in names and bool({"coverage.json", "performance.json"} & names)
            if not live and not offline:
                continue
            files, modified = {}, []
            for name in names.intersection(FILES):
                try:
                    path = (directory / name).resolve()
                    if path.parent != directory or not path.is_file():
                        continue
                    stamp = path.stat().st_mtime
                except (OSError, RuntimeError):
                    continue
                files[name] = path
                modified.append(stamp)
            if not modified:
                continue
            report = read_object(files.get("live_report.json" if live else "performance.json"))
            coverage = read_object(files.get("coverage.json"))
            source = report.get("source") if live else "offline"
            if source not in ("live", "replay", "offline"):
                source = "live"
            status = report.get("status", "completed" if offline and coverage else "unknown")
            label = directory.relative_to(self.root).as_posix()
            key = hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]
            runs.append(Run(directory, files, key, label, source,
                            status if status in STATUSES else "unknown", max(modified), report, coverage))
        return sorted(runs, key=lambda run: (run.updated, run.label), reverse=True)

    def locate(self, run_id):
        return next((run for run in self.discover() if run.key == run_id), None)

    def snapshot(self, run, *, address="", port=None, detector="", page=1, page_size=20):
        fragments = read_snapshot(run, "fragments.csv", csv_snapshot)
        decisions = read_snapshot(run, "flow_decisions.csv", decision_snapshot) or {}
        alerts, detectors, minutes = (read_snapshot(run, "alerts.csv", alert_snapshot)
                                      or ((), (), {"axis": "minutes", "points": [], "total": 0}))
        query = address.strip().casefold()
        matches = [row for row in alerts
                   if (not query or query in row["src_ip"].casefold() or query in row["dst_ip"].casefold())
                   and (port is None or port in (row["src_port"], row["dst_port"]))
                   and (not detector or detector in row["detectors"])]
        pages = max(1, (len(matches) + page_size - 1) // page_size)
        current = min(page, pages)
        offset = (current - 1) * page_size
        return {
            "run": run.public(), "summary": summary_for(run, fragments, decisions, alerts),
            "activity": activity_for(fragments, decisions, minutes),
            "alerts": {"rows": matches[offset:offset + page_size],
                       "detectors": list(detectors),
                       "total": len(alerts), "matched": len(matches), "page": current, "pages": pages},
        }
