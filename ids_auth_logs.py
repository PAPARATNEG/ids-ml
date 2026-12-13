"""Найти повторные неудачные попытки входа по журналам Grafana и Gitea."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
import json
from pathlib import Path
import re
import shlex
import sys
from time import perf_counter


APPLICATIONS = ("grafana", "gitea")
ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
GITEA_WEB_FAILURE = re.compile(
    r"^(?P<stamp>\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
    r"\S*auth\.go:\d+:SignInPost\(\)\s+\[[IWE]\]\s+"
    r"Failed authentication attempt for \S+ from "
    r"(?P<client>\[[0-9a-fA-F:.]+\]:\d+|[0-9.]+:\d+|[0-9a-fA-F:.]+)"
    r"(?=:\s|\s|$)"
)
ALERT_FIELDS = ("row_index", "capture", "Timestamp", "Src IP", "detectors", "failure_count")


@dataclass(frozen=True)
class Failure:
    application: str
    address: str
    at: datetime


def canonical_ip(value: str) -> str:
    try:
        address = ip_address(value)
    except ValueError:
        host, port = value.rsplit(":", 1)
        if not (port.isdecimal() and 0 < int(port) <= 65535):
            raise ValueError("Invalid client port") from None
        address = ip_address(host.removeprefix("[").removesuffix("]"))
    return str(getattr(address, "ipv4_mapped", None) or address)


def parse_grafana(line: str) -> Failure | None:
    line = line.strip()
    if "Request Completed" not in line or "/login" not in line:
        return None
    if line.startswith("{"):
        fields = json.loads(line)
    else:
        fields = dict(part.split("=", 1) for part in shlex.split(line) if "=" in part)
    route = fields.get("handler") or fields.get("path")
    if (fields.get("logger"), fields.get("msg"), fields.get("method"), route,
            str(fields.get("status")), fields.get("errorMessageID")) != (
            "context", "Request Completed", "POST", "/login", "401", "password-auth.failed"):
        return None
    at = datetime.fromisoformat(fields["t"])
    if at.utcoffset() is None:
        raise ValueError("Grafana authentication records require a timezone")
    return Failure("grafana", canonical_ip(fields["remote_addr"]), at.astimezone(timezone.utc))


def parse_gitea(line: str) -> Failure | None:
    match = GITEA_WEB_FAILURE.match(ANSI_COLOR.sub("", line))
    if match is None:
        return None
    date, time = match["stamp"].split(" ", 1)
    at = datetime.fromisoformat(date.replace("/", "-") + "T" + time).replace(tzinfo=timezone.utc)
    return Failure("gitea", canonical_ip(match["client"]), at)


def read_failures(application: str, path: Path) -> tuple[list[Failure], int]:
    parse = {"grafana": parse_grafana, "gitea": parse_gitea}[application]
    failures = []
    lines = 0
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for lines, line in enumerate(stream, start=1):
            try:
                failure = parse(line)
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path.name}, строка {lines}: некорректная запись входа") from error
            if failure is not None:
                failures.append(failure)
    return failures, lines


def detect(failures: list[Failure], window_seconds: int, minimum_failures: int) -> list[Failure]:
    """Выдать одну тревогу при первом достижении клиентом порога в приложении."""
    if window_seconds < 1 or minimum_failures < 2:
        raise ValueError("Окно должно быть положительным, число отказов должно быть не меньше двух.")
    window = timedelta(seconds=window_seconds)
    active = deque()
    counts = Counter()
    alerts = []
    for event in sorted(failures, key=lambda failure: failure.at):
        earliest = event.at - window
        while active and active[0][0] < earliest:
            _, expired = active.popleft()
            counts[expired] -= 1
            if counts[expired] == 0:
                del counts[expired]
        client = event.application, event.address
        active.append((event.at, client))
        counts[client] += 1
        if counts[client] == minimum_failures:
            alerts.append(event)
    return alerts


def analyze(inputs: dict[str, Path], output: Path, window_seconds: int, minimum_failures: int) -> int:
    started = perf_counter()
    failures, source_counts = [], {}
    for application, path in inputs.items():
        found, lines = read_failures(application, path)
        failures.extend(found)
        source_counts[application] = {"log": path.name, "lines_read": lines, "login_failures": len(found)}
    alerts = detect(failures, window_seconds, minimum_failures)
    elapsed = perf_counter() - started
    output.mkdir(parents=True, exist_ok=False)
    with (output / "alerts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(ALERT_FIELDS)
        for row, event in enumerate(alerts):
            writer.writerow((row, event.application, event.at.isoformat(), event.address,
                             f"auth_bruteforce_{event.application}", minimum_failures))
    report = {
        "status": "completed", "input_kind": "application_authentication_logs",
        "window_seconds": window_seconds, "minimum_failures": minimum_failures,
        "inputs": source_counts, "alerts": len(alerts), "total": {"wall_seconds": elapsed},
    }
    (output / "performance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "technical_report.md").write_text(
        "# Анализ журналов аутентификации\n\n"
        f"Порог — {minimum_failures} отказов от одного адреса в одном приложении за {window_seconds} с.\n\n"
        f"Распознано отказов — {len(failures)}. Создано тревог — {len(alerts)}.\n",
        encoding="utf-8",
    )
    return len(alerts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for application in APPLICATIONS:
        parser.add_argument(f"--{application}-log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--minimum-failures", type=int, default=5)
    args = parser.parse_args(argv)
    inputs = {application: path for application in APPLICATIONS
              if (path := getattr(args, f"{application}_log")) is not None}
    if not inputs:
        parser.error("Укажите хотя бы один журнал через --grafana-log или --gitea-log.")
    try:
        total = analyze(inputs, args.output, args.window_seconds, args.minimum_failures)
    except (OSError, ValueError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1
    print(f"Тревог по журналам входа — {total}. Результаты в {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
