"""Проверить записанные HTTP-запросы на XSS и SQL-инъекции через libinjection."""

import argparse
from collections import Counter
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from html import unescape
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter
from urllib.parse import unquote_to_bytes
from xml.etree import ElementTree


MAX_BODY = 64 * 1024
MAX_TARGET = 16 * 1024
MAX_FIELDS = 256
DETECTORS = ("http_xss", "http_sql_injection")
ALERT_FIELDS = (
    "row_index", "capture", "Timestamp", "Src IP", "Dst IP", "Src Port",
    "Dst Port", "Protocol", "detectors", "http_method", "frame_number",
)
ABSOLUTE_HTTP_URL = re.compile(rb"^https?://[^/?#]*", re.IGNORECASE)
NUMERIC_LIST = re.compile(rb"-?[0-9]+(?:--?[0-9]+){3,}")


@dataclass(frozen=True)
class Request:
    target: bytes
    body: bytes = b""
    content_type: str = ""
    missing_body: bool = False
    method: str = ""
    timestamp: str = ""
    source: str = ""
    destination: str = ""
    source_port: str = ""
    destination_port: str = ""
    frame: str = ""


@dataclass(frozen=True)
class Inspection:
    matches: tuple[str, ...]
    partial: bool


def form_values(data: bytes):
    for pair in data.split(b"&"):
        key, separator, value = pair.partition(b"=")
        if key:
            yield unquote_to_bytes(key.replace(b"+", b" "))
        if separator and value:
            yield unquote_to_bytes(value.replace(b"+", b" "))


def json_values(value):
    if isinstance(value, str):
        yield value.encode("utf-8", errors="replace")
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from json_values(item)


def xss_path(path: bytes) -> bytes:
    # Передаём анализатору HTML полный путь, чтобы он учитывал связи между сегментами.
    decoded = unquote_to_bytes(unquote_to_bytes(path))
    if b"&" in decoded:
        decoded = unescape(decoded.decode("utf-8", errors="replace")).encode("utf-8")
    return decoded


class InjectionDetector:
    def __init__(self, library: str):
        engine = ctypes.CDLL(library)
        self.xss = engine.libinjection_xss
        self.xss.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
        self.xss.restype = ctypes.c_int
        self.sqli = engine.libinjection_sqli
        self.sqli.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p)
        self.sqli.restype = ctypes.c_int

    def inspect(self, request: Request) -> Inspection:
        partial = request.missing_body or len(request.target) > MAX_TARGET
        path, _, query = ABSOLUTE_HTTP_URL.sub(b"", request.target[:MAX_TARGET]).partition(b"?")
        fields = [(unquote_to_bytes(part), "path") for part in path.split(b"/") if part]
        fields.extend((value, "query") for value in form_values(query))
        if len(request.body) > MAX_BODY:
            partial = True
        elif request.body:
            content_type = request.content_type.partition(";")[0].strip().lower()
            if content_type == "application/x-www-form-urlencoded":
                fields.extend((value, "body") for value in form_values(request.body))
            elif content_type == "application/json" or content_type.endswith("+json"):
                try:
                    # Сохраняем повторяющиеся ключи, чтобы проверить каждое значение.
                    payload = json.loads(request.body, object_pairs_hook=list)
                    fields.extend((value, "body") for value in json_values(payload))
                except (ValueError, RecursionError):
                    partial = True
            elif content_type in ("text/plain", "text/html", "application/xml", "text/xml"):
                fields.append((request.body, "body"))
            else:
                partial = True
        fingerprint = ctypes.create_string_buffer(8)
        matches = set()
        normalized_path = xss_path(path)
        if normalized_path:
            path_result = self.xss(normalized_path, len(normalized_path))
            if path_result == 1:
                matches.add(DETECTORS[0])
            partial |= path_result < 0
        sql_path_result = None
        for value, origin in fields[:MAX_FIELDS]:
            xss = self.xss(value, len(value)) if DETECTORS[0] not in matches else 0
            sqli = 0
            if DETECTORS[1] not in matches and not (origin == "query" and NUMERIC_LIST.fullmatch(value)):
                sqli = self.sqli(value, len(value), fingerprint)
            if origin == "path" and sqli == 1:
                # Проверяем срабатывание по всему пути перед тревогой по отдельному сегменту.
                if sql_path_result is None:
                    decoded_path = unquote_to_bytes(path)
                    sql_path_result = self.sqli(decoded_path, len(decoded_path), fingerprint)
                sqli = sql_path_result
            if xss == 1:
                matches.add(DETECTORS[0])
            if sqli == 1:
                matches.add(DETECTORS[1])
            partial |= xss < 0 or sqli < 0
            if len(matches) == len(DETECTORS):
                break
        return Inspection(tuple(name for name in DETECTORS if name in matches),
                          partial or len(fields) > MAX_FIELDS)


def read_pcap(path: Path, tshark: str, ports: list[int]):
    command = [tshark, "-n", "-r", str(path), "-Y", "http.request && tcp", "-T", "pdml"]
    for port in ports:
        command.extend(("-d", f"tcp.port=={port},http"))
    with TemporaryFile() as errors, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=errors,
    ) as process:
        try:
            events = ElementTree.iterparse(process.stdout, events=("start", "end"))
            _, root = next(events)
            for event, packet in events:
                if event == "end" and packet.tag == "packet":
                    yield from packet_requests(packet)
                    root.remove(packet)
            if process.wait():
                raise ValueError(f"TShark не смог прочитать {path.name}.")
        except ElementTree.ParseError as error:
            raise ValueError(f"TShark вернул неполные данные для {path.name}.") from error
        finally:
            if process.poll() is None:
                process.kill()


def packet_requests(packet):
    fields = {field.get("name"): field.get("show", "") for field in packet.iter("field")}
    stamp = fields.get("frame.time_epoch")
    timestamp = datetime.fromtimestamp(float(stamp), timezone.utc).isoformat() if stamp else ""
    for protocol in packet.findall("./proto[@name='http']"):
        http = {field.get("name"): field for field in protocol.iter("field")}
        if "http.request.method" not in http or "http.request.uri" not in http:
            continue
        target = http["http.request.uri"]
        raw_target = target.get("value")
        body_field = http.get("http.file_data")
        raw_body = body_field.get("value", "") if body_field is not None else ""
        content_length = http.get("http.content_length")
        expected = content_length.get("show", "0") if content_length is not None else "0"
        transfer_encoded = "http.transfer_encoding" in http
        body = bytes.fromhex(raw_body) if raw_body else b""
        content_encoding = http.get("http.content_encoding")
        compressed = content_encoding is not None and content_encoding.get("show", "") != "identity"
        missing = not body and (transfer_encoded or expected != "0")
        if body and not (transfer_encoded or compressed) and expected.isdecimal():
            missing |= int(expected) > len(body)
        content_type = http.get("http.content_type")
        yield Request(
            target=bytes.fromhex(raw_target) if raw_target else target.get("show", "").encode(),
            body=body,
            content_type=content_type.get("show", "") if content_type is not None else "",
            missing_body=missing,
            method=http["http.request.method"].get("show", ""),
            timestamp=timestamp,
            source=fields.get("ipv6.src") or fields.get("ip.src", ""),
            destination=fields.get("ipv6.dst") or fields.get("ip.dst", ""),
            source_port=fields.get("tcp.srcport", ""),
            destination_port=fields.get("tcp.dstport", ""),
            frame=fields.get("frame.number", ""),
        )


def analyze(detector: InjectionDetector, requests, capture: str, output: Path) -> Counter:
    started = perf_counter()
    counts = Counter({"requests": 0, "alerts": 0, "partial_requests": 0, **dict.fromkeys(DETECTORS, 0)})
    output.mkdir(parents=True, exist_ok=False)
    temporary_csv = output / "alerts.tmp"
    try:
        with temporary_csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(ALERT_FIELDS)
            for index, request in enumerate(requests):
                inspection = detector.inspect(request)
                counts["requests"] += 1
                counts["partial_requests"] += inspection.partial
                if inspection.matches:
                    counts["alerts"] += 1
                    counts.update(inspection.matches)
                    writer.writerow((index, capture, request.timestamp, request.source, request.destination,
                                     request.source_port, request.destination_port, 6,
                                     "|".join(inspection.matches), request.method, request.frame))
        report = {"status": "completed", "input_kind": "http_requests", "capture": capture,
                  "http": dict(counts), "total": {"wall_seconds": perf_counter() - started}}
        (output / "performance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary_csv.rename(output / "alerts.csv")
        (output / "technical_report.md").write_text(
            "# HTTP-анализ XSS и SQL Injection\n\n"
            f"Запросов — {counts['requests']}. Тревог — {counts['alerts']}. "
            f"Запросов с неполным анализом — {counts['partial_requests']}.\n",
            encoding="utf-8",
        )
    finally:
        temporary_csv.unlink(missing_ok=True)
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tshark", default="tshark")
    parser.add_argument("--library", default="/usr/local/lib/libinjection.so")
    parser.add_argument("--http-port", type=int, action="append", default=[])
    args = parser.parse_args(argv)
    if any(not 1 <= port <= 65535 for port in args.http_port):
        parser.error("HTTP-порт должен быть указан числом от 1 до 65535.")
    try:
        requests = read_pcap(args.pcap, args.tshark, args.http_port)
        counts = analyze(InjectionDetector(args.library), requests, args.pcap.name, args.output)
    except (AttributeError, OSError, ValueError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1
    print(f"HTTP-запросов — {counts['requests']}. Тревог — {counts['alerts']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
