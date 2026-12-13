"""Запустить сохранённую офлайн-IDS для файла PCAP или PCAPNG."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from normalize_pcap_link import convert as normalize_link


PROJECT = Path(__file__).resolve().parent
RUNTIME = Path("/opt")
if os.name == "nt":
    RUNTIME = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / "IDS_PCAP_20261203_021548"
CFM_BUILD = "CICFlowMeter-91140973f64c3b4e94f5e5ce578284086570226b"
IDS_PATHS = {
    "coverage-run": "runs/cicids_coverage_final",
    "base-model": "runs/pcap_adaptation_bounded/adapted.joblib",
    "training-run": "runs/ids_http_mud_calibrated",
    "policy": "runs/ids_http_mud_calibrated/http_with_retries.json",
    "botnet-run": "runs/ids_botnet_v3",
    "web-followup": "runs/ids_sql_injection_review/guarded_context_manifest.json",
    "reuse": "runs/ids_iot_protocols/accepted_iot",
}
PACKAGES = ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "joblib", "threadpoolctl", "psutil")
PROTOCOLS = {"0": "Прочие", "1": "ICMP", "6": "TCP", "17": "UDP", "58": "ICMPv6"}
LINKS_TO_NORMALIZE = frozenset(("linux-sll", "linux-sll2", "null", "loop"))


class RunError(Exception):
    """Ошибка выполнения офлайн-анализа."""


@dataclass(frozen=True)
class Tools:
    capinfos: Path
    editcap: Path
    java: Path
    library: Path
    npcap: Path | None = None
    subst: Path | None = None


@dataclass(frozen=True)
class CaptureInfo:
    format: str
    encapsulation: str
    packets: int


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise RunError(f"Не найден {label} {path}")
    return path


def check_input(path: Path) -> Path:
    require_file(path, "входной файл")
    if path.suffix.casefold() not in {".pcap", ".pcapng"}:
        raise RunError(f"Ожидается файл с расширением .pcap или .pcapng. Получен {path}")
    if path.stat().st_size == 0:
        raise RunError(f"Входной файл пуст. Проверьте запись {path}")
    return path


def check_tools(args) -> Tools:
    windows = os.name == "nt"
    if not windows and sys.platform != "linux":
        raise RunError("Офлайн-тракт CICFlowMeter поддерживается в Windows и Linux.")
    missing = [name for name in PACKAGES if find_spec(name) is None]
    if missing:
        raise RunError(f"В Python отсутствуют пакеты {', '.join(missing)}. Используйте окружение IDS с requirements-train.txt.")
    suffix = ".exe" if windows else ""
    npcap = subst = None
    if windows:
        system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        npcap = system32 / "Npcap"
        require_file(npcap / "wpcap.dll", "Npcap")
        require_file(npcap / "Packet.dll", "драйверный компонент Npcap")
        subst = require_file(system32 / "subst.exe", "subst")
    library = (args.cicflowmeter_dir / "lib").resolve()
    if not (library / "native").is_dir() or not any(library.glob("*.jar")):
        raise RunError(f"Не найдена собранная версия CICFlowMeter в {args.cicflowmeter_dir}.")
    if not windows:
        require_file(library / "native/libjnetpcap.so", "библиотека jNetPcap для Linux")
    tools = Tools(require_file(args.wireshark_dir / f"capinfos{suffix}", "capinfos"),
                  args.wireshark_dir / f"editcap{suffix}",
                  require_file(args.java, "исполняемый файл Java"), library, npcap, subst)
    for path in (PROJECT / "train_ids_iot.py",
                 PROJECT / IDS_PATHS["coverage-run"] / "manifest.json",
                 PROJECT / IDS_PATHS["coverage-run"] / "metrics_by_attack_type.csv",
                 PROJECT / IDS_PATHS["coverage-run"] / "models/fold_0.joblib",
                 PROJECT / IDS_PATHS["base-model"],
                 PROJECT / IDS_PATHS["training-run"] / "http_models.joblib",
                 PROJECT / IDS_PATHS["training-run"] / "manifest.json",
                 PROJECT / IDS_PATHS["policy"],
                 PROJECT / IDS_PATHS["botnet-run"] / "botnet_detector.joblib",
                 PROJECT / IDS_PATHS["botnet-run"] / "manifest.json",
                 PROJECT / IDS_PATHS["web-followup"],
                 PROJECT / IDS_PATHS["reuse"] / "iot_detectors.joblib",
                 PROJECT / IDS_PATHS["reuse"] / "manifest.json"):
        require_file(path, "артефакт IDS")
    if args.modbus_clients is not None:
        require_file(args.modbus_clients, "профиль клиентов Modbus")
    return tools


def run_command(command, log: Path, stage: str, *, env=None, execute=subprocess.run) -> None:
    with log.open("wb") as stream:
        try:
            result = execute(command, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        except OSError as error:
            raise RunError(f"Не удалось запустить этап «{stage}». {error}") from error
    if result.returncode:
        raise RunError(f"Этап «{stage}» завершился с кодом {result.returncode}. Подробности в {log}")


def log_tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16384))
        return stream.read().decode("utf-8", errors="replace")


def capture_info(path: Path, capinfos: Path, log: Path, *, execute=subprocess.run) -> CaptureInfo:
    run_command([capinfos, "-t", "-E", "-c", "-M", "-T", "-r", path], log, "проверка записи", execute=execute)
    for line in reversed(log_tail(log).splitlines()):
        parts = line.rsplit("\t", 3)
        if len(parts) != 4 or parts[1] not in {"pcap", "pcapng"} or not parts[3].isdigit():
            continue
        return CaptureInfo(parts[1], parts[2], int(parts[3]))
    raise RunError(f"Не удалось подтвердить формат и число пакетов. См. {log}")


def prepare_pcap(source: Path, info: CaptureInfo, destination: Path, tools: Tools, logs: Path, *,
                 execute=subprocess.run) -> None:
    normalize = info.encapsulation in LINKS_TO_NORMALIZE
    if info.packets and info.encapsulation != "ether" and not normalize:
        raise RunError(f"Канальный уровень {info.encapsulation} не поддерживается. "
                       "Ожидается Ethernet, Linux cooked или loopback.")
    current = source
    if info.format == "pcapng":
        require_file(tools.editcap, "editcap")
        current = destination.with_suffix(".converted.pcap") if normalize else destination
        run_command([tools.editcap, "-F", "pcap", source, current], logs / "editcap.log", "преобразование PCAPNG",
                    execute=execute)
    if normalize:
        try:
            if normalize_link(current, destination) != info.packets:
                raise RunError("Число пакетов после преобразования в Ethernet расходится с исходной записью.")
        finally:
            if current != source:
                current.unlink(missing_ok=True)
    elif current == source:
        shutil.copyfile(source, destination)
        return
    prepared = capture_info(destination, tools.capinfos, logs / "prepared_pcap.log", execute=execute)
    expected_link = "ether" if normalize else info.encapsulation
    if prepared != CaptureInfo("pcap", expected_link, info.packets):
        raise RunError("Формат, канальный уровень или число пакетов изменились при подготовке PCAP.")


def ascii_path(path: Path, anchor: Path, subst: Path, mappings: dict[Path, Path], *, execute=subprocess.run) -> Path:
    if str(path).isascii():
        return path
    if not str(path.relative_to(anchor)).isascii():
        last = max(index for index, part in enumerate(path.parts) if not part.isascii())
        anchor = Path(*path.parts[:last + 1])
        if not anchor.is_dir():
            raise RunError(f"Исполняемому файлу нужен путь с ASCII-именем. Проверьте {path}")
    if anchor not in mappings:
        for letter in "RSTUVWXYZDEFGHIJKLMNOPQ":
            drive = Path(f"{letter}:\\")
            if drive in mappings.values():
                continue
            result = execute([subst, f"{letter}:", anchor], capture_output=True)
            if result.returncode == 0:
                mappings[anchor] = drive
                break
        else:
            raise RunError(f"Не удалось подключить временную букву диска для {anchor}")
    return mappings[anchor] / path.relative_to(anchor)


def extract_flows(pcap: Path, flows: Path, tools: Tools, packets: int, log: Path, *, execute=subprocess.run,
                  ipv6_archive: Path | None = None) -> dict:
    mappings = {}
    env = os.environ.copy()
    java, library, input_path, output_path = tools.java, tools.library, pcap, flows
    try:
        if tools.subst is not None:
            env["PATH"] = str(tools.npcap) + os.pathsep + env.get("PATH", "")
            runtime = RUNTIME.resolve()
            java_root = runtime if java.is_relative_to(runtime) else java.parent.parent
            cfm_root = runtime if library.is_relative_to(runtime) else library
            java = ascii_path(java, java_root, tools.subst, mappings, execute=execute)
            library = ascii_path(library, cfm_root, tools.subst, mappings, execute=execute)
            input_path = ascii_path(pcap, flows.parent, tools.subst, mappings, execute=execute)
            output_path = ascii_path(flows, flows.parent, tools.subst, mappings, execute=execute)
            if ipv6_archive is not None:
                ipv6_archive = ascii_path(ipv6_archive, PROJECT, tools.subst, mappings, execute=execute)
        else:
            native = str(library / "native")
            previous = env.get("LD_LIBRARY_PATH")
            env["LD_LIBRARY_PATH"] = os.pathsep.join((native, previous)) if previous else native
        classpath = str(library / "*")
        settings = []
        if ipv6_archive is not None:
            classpath = f"{ipv6_archive}{os.pathsep}{classpath}"
            settings.append("-Dids.ipv6=true")
        run_command([java, "-Xmx4g", *settings, f"-Djava.library.path={library / 'native'}", "-cp", classpath,
                     "cic.cs.unb.ca.ifm.Cmd", input_path, output_path], log, "CICFlowMeter", env=env, execute=execute)
    finally:
        for drive in reversed(list(mappings.values())):
            try:
                result = execute([tools.subst, drive.drive, "/D"], capture_output=True)
                released = result.returncode == 0
            except OSError:
                released = False
            if not released:
                print(f"Не удалось отключить временный диск {drive.drive}", file=sys.stderr)
    tail = log_tail(log)
    stats = re.search(r"Packet stats:\s*Total=(\d+),\s*Valid=(\d+),\s*Discarded=(\d+)", tail)
    lines = re.search(r"is done\. total (\d+) flows", tail)
    if stats is None or lines is None:
        raise RunError(f"CICFlowMeter не подтвердил завершение обработки. См. {log}")
    total, valid, discarded = map(int, stats.groups())
    if total != packets or total != valid + discarded:
        raise RunError(f"Счётчики пакетов CICFlowMeter расходятся с проверкой записи. См. {log}")
    return {"total": total, "accepted": valid, "discarded": discarded, "csv_lines": int(lines[1])}


def classify(flows: Path, destination: Path, jobs: int, clients: Path | None, log: Path, *,
             execute=subprocess.run) -> None:
    command = [sys.executable, PROJECT / "train_ids_iot.py"]
    for flag, path in IDS_PATHS.items():
        command.extend((f"--{flag}", PROJECT / path))
    command.extend(("--input", flows, "--without-labels", "--output-dir", destination, "--jobs", str(jobs)))
    if clients is not None:
        command.extend(("--modbus-clients", clients))
    run_command(command, log, "классификация IDS", execute=execute)


def eligible_rows(frame, flow_columns, *, scan_enabled: bool):
    import numpy as np
    from cicids_all_days import model_matrix
    import ids_botnet_context as botnet
    import ids_flow_rules as rules
    import ids_http_context as web
    import ids_iot_context as iot

    _, eligible = model_matrix(frame, flow_columns)
    outside = np.flatnonzero(~eligible)
    if not len(outside):
        return eligible
    # Допуск в каждую ветвь определяется по самой строке. История не меняет этот набор строк.
    subset = frame.iloc[outside].reset_index(drop=True)
    eligible[outside[web.build(subset).rows]] = True
    for branch in (*botnet.build(subset).values(), *iot.build(subset).values()):
        eligible[outside[branch.rows]] = True
    if scan_enabled:
        eligible[outside[rules.scan(subset, *rules.completion_times(subset)).rows]] = True
    # В ветвь загрузок попадают только потоки с persistent_upload, допущенные через model_matrix.
    return eligible


def flow_coverage(flows: Path, alerts: Path, expected_rows: int, *, windows_profile: Path | None = None,
                  ipv6_dns: tuple[Path, Path] | None = None,
                  botnet_service_context: tuple[Path, Path] | None = None) -> dict:
    import joblib
    import pandas as pd
    from ids_iot_context import COLUMNS

    # Классификатор уже сверил эти локальные артефакты с сохранённым манифестом.
    model = joblib.load(PROJECT / IDS_PATHS["base-model"])
    manifest = json.loads((PROJECT / IDS_PATHS["botnet-run"] / "manifest.json").read_text(encoding="utf-8"))
    columns = model["flow_columns"]
    frame = pd.read_csv(flows, usecols=set(columns).union(COLUMNS), low_memory=False,
                        dtype=dict.fromkeys(("Timestamp", "Src IP", "Dst IP"), "string"))
    if len(frame) != expected_rows:
        raise RunError("Число строк CSV расходится с журналом CICFlowMeter.")
    eligible = eligible_rows(frame, columns, scan_enabled="scan" in manifest["settings"])
    windows_result = None
    if windows_profile is not None:
        from ids_windows_profile import append_alerts

        windows_result = append_alerts(flows, alerts, windows_profile, eligible)
    dns_result = None
    if ipv6_dns is not None:
        from ids_ipv6_dns import append_alerts as append_dns_alerts

        capture, tshark = ipv6_dns
        dns_result = append_dns_alerts(capture, flows, alerts, tshark, eligible)
    services_result = None
    if botnet_service_context is not None:
        from ids_botnet_services import append_alerts as append_service_alerts

        capture, tshark = botnet_service_context
        services_result = append_service_alerts(capture, flows, alerts, tshark, eligible)
    with alerts.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "row_index" not in reader.fieldnames:
            raise RunError(f"Не найдено поле row_index в {alerts}")
        indices = [int(row["row_index"]) for row in reader]
    if len(set(indices)) != len(indices) or any(row < 0 or row >= len(frame) or not eligible[row] for row in indices):
        raise RunError("Номера строк тревог расходятся с областью оценки IDS.")

    frame = pd.DataFrame({"protocol": frame["Protocol"].astype("string").fillna("unknown"), "eligible": eligible})
    by_protocol = {}
    for code, group in frame.groupby("protocol", sort=True):
        by_protocol[code] = {"total": len(group), "classified": int(group.eligible.sum()),
                             "skipped": int((~group.eligible).sum())}
    classified = int(eligible.sum())
    summary = {"flows_exported": len(frame), "flows_classified": classified, "flows_skipped": len(frame) - classified,
               "alerts": len(indices), "alert_fraction": len(indices) / classified if classified else None,
               "flows_by_protocol": by_protocol}
    if windows_result is not None:
        summary["windows_profile"] = windows_result
    if dns_result is not None:
        summary["ipv6_dns"] = dns_result
    if services_result is not None:
        summary["botnet_service_context"] = services_result
    return summary


def write_report(output: Path, info: dict) -> None:
    status = {"completed": "Обработка завершена", "failed": "Обработка прервана",
              "interrupted": "Обработка остановлена пользователем"}
    lines = ["# Отчёт офлайн IDS", "", status[info["status"]] + ".", "", f"Запись `{info['input']}`."]
    if "capture" in info:
        capture = info["capture"]
        lines += ["", f"Формат `{capture['format']}`. Тип канального уровня `{capture['encapsulation']}`.",
                  f"Пакетов в записи — {capture['packets']:,}."]
    if "packets" in info:
        packets = info["packets"]
        lines += [f"CICFlowMeter принял {packets['accepted']:,} пакетов и отбросил {packets['discarded']:,}."]
    if "model_sha256" in info:
        lines += ["", f"SHA-256 комплекта IoT `{info['model_sha256']}`."]
    if "vertical_scan" in info:
        scan = info["vertical_scan"]
        lines += ["", f"Детектор `vertical_scan` сработал на {scan['hits']:,} потоках. "
                  f"Дополнительных тревог — {scan['new_alerts']:,}."]
    if "coverage" in info:
        coverage = info["coverage"]
        lines += ["", f"Потоков выгружено — {coverage['flows_exported']:,}. "
                  f"Оценено — {coverage['flows_classified']:,}. Пропущено — {coverage['flows_skipped']:,}.",
                  f"Подозрительных потоков — {coverage['alerts']:,}.", "",
                  "| Протокол | Выгружено | Оценено | Пропущено |", "|---|---:|---:|---:|"]
        for code, group in coverage["flows_by_protocol"].items():
            lines.append(f"| {PROTOCOLS.get(code, code)} | {group['total']} | {group['classified']} | {group['skipped']} |")
        lines += ["", "Файлы результата `alerts.csv`, `run.json`, `coverage.json` и CSV в каталоге `flows`.",
                  "Доля тревог при наличии оценённых потоков рассчитана по пригодным входам. Метрики с контрольными метками требуют отдельного аудита."]
    if "error" in info:
        lines += ["", info["error"], "Журналы этапов находятся в каталоге `logs`."]
    lines += ["", "Время, загрузка CPU и пик памяти записаны в `performance.json`."]
    (output / "technical_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_performance(output: Path, info: dict, timing: dict) -> None:
    packets = info.get("packets", {})
    coverage = info.get("coverage", {})
    counts = {
        "packets_recorded": info.get("capture", {}).get("packets"),
        "packets_accepted": packets.get("accepted"),
        "packets_discarded": packets.get("discarded"),
        "flows_exported": info.get("flows_exported"),
        "flows_classified": coverage.get("flows_classified"),
        "flows_skipped": coverage.get("flows_skipped"),
        "alerts": coverage.get("alerts"),
    }
    rates = dict.fromkeys(("exported_flows_per_second", "classified_flows_per_second",
                           "classification_flows_per_second"))
    if info["status"] == "completed":
        elapsed = timing["total"]["wall_seconds"]
        classification = timing["stages"]["classification"]["wall_seconds"]
        rates.update(
            exported_flows_per_second=counts["flows_exported"] / elapsed if elapsed else None,
            classified_flows_per_second=counts["flows_classified"] / elapsed if elapsed else None,
            classification_flows_per_second=counts["flows_classified"] / classification if classification else None,
        )
    report = {
        "schema_version": 1,
        "status": info["status"],
        "input": info["input"],
        "input_bytes": info["input_bytes"],
        "jobs": info["jobs"],
        **timing,
        "counts": counts,
        "throughput": rates,
    }
    if "error" in info:
        report["error"] = info["error"]
    (output / "performance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args) -> dict:
    source = check_input(args.input.resolve())
    tools = check_tools(args)
    from ids_performance import RunProfiler

    profiler = RunProfiler()
    execute = profiler.run_process
    info = {"input": str(source), "input_bytes": source.stat().st_size, "jobs": args.jobs, "status": "failed"}
    vertical_scan = getattr(args, "vertical_scan", False)
    options = {}
    if getattr(args, "windows_profile", False):
        from ids_windows_profile import ARTIFACT

        options["windows_profile"] = require_file(PROJECT / ARTIFACT, "модель профиля Windows")
    dns_options = ("ipv6_dns", "botnet_service_context")
    for option in dns_options:
        if not getattr(args, option, False):
            continue
        executable = "tshark.exe" if os.name == "nt" else "tshark"
        options[option] = (source, require_file(args.wireshark_dir / executable, "TShark"))
    extraction = {}
    if getattr(args, "ipv6", False) or "ipv6_dns" in options:
        bundle = PROJECT / "docker" if os.name == "nt" else RUNTIME / "cicflowmeter"
        extraction["ipv6_archive"] = require_file(bundle / "ipv6/CICFlowMeter-4.0.jar", "модуль IPv6 CICFlowMeter")
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RunError(f"Каталог результата уже существует. Укажите новый путь вместо {output}") from error
    logs = output / "logs"
    flows_dir = output / "flows"
    logs.mkdir()
    flows_dir.mkdir()
    try:
        with profiler:
            with profiler.stage("capture_validation"):
                capture = capture_info(source, tools.capinfos, logs / "capture.log", execute=execute)
                info["capture"] = asdict(capture)
            print(f"Проверена запись. Пакетов {capture.packets:,}.", flush=True)
            with TemporaryDirectory(prefix="work_", dir=output) as temp:
                work = Path(temp).resolve()
                work.relative_to(output)
                prepared = work / "capture.pcap"
                with profiler.stage("pcap_preparation"):
                    prepare_pcap(source, capture, prepared, tools, logs, execute=execute)
                with profiler.stage("feature_extraction"):
                    info["packets"] = extract_flows(prepared, flows_dir, tools, capture.packets,
                                                    logs / "cicflowmeter.log", execute=execute, **extraction)
                    flows = require_file(flows_dir / "capture.pcap_Flow.csv", "CSV потоков CICFlowMeter")
                    info["flows_exported"] = info["packets"]["csv_lines"] - 1
                print("Потоки выгружены. Запускается сохранённая IDS.", flush=True)
                result = work / "ids"
                with profiler.stage("classification"):
                    classify(flows, result, args.jobs, args.modbus_clients, logs / "ids.log", execute=execute)
                    alerts = require_file(result / "alerts.csv", "журнал тревог IDS")
                    if vertical_scan:
                        from ids_scan_followup import append_alerts

                        minimum = getattr(args, "scan_min_ports", None)
                        if minimum is None:
                            info["vertical_scan"] = append_alerts(flows, alerts)
                        else:
                            info["vertical_scan"] = append_alerts(flows, alerts, min_ports=minimum)
                            info["vertical_scan"]["min_previous_ports"] = minimum
                with profiler.stage("result_export"):
                    reference = require_file(result / "run.json", "манифест прогона IDS")
                    coverage = flow_coverage(flows, alerts, info["flows_exported"], **options)
                    coverage["packets_recorded"] = capture.packets
                    coverage["packets_accepted"] = info["packets"]["accepted"]
                    coverage["packets_discarded"] = info["packets"]["discarded"]
                    info["coverage"] = coverage
                    manifest = json.loads(reference.read_text(encoding="utf-8"))
                    info["model_sha256"] = manifest["model_sha256"]
                    if vertical_scan:
                        manifest["vertical_scan"] = info["vertical_scan"]
                    if "windows_profile" in coverage:
                        manifest["windows_profile"] = coverage["windows_profile"]
                    if extraction:
                        manifest["ipv6"] = True
                    if "ipv6_dns" in coverage:
                        manifest["ipv6_dns"] = coverage["ipv6_dns"]
                    if "botnet_service_context" in coverage:
                        manifest["botnet_service_context"] = coverage["botnet_service_context"]
                    if vertical_scan or options or extraction:
                        reference.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    alerts.rename(output / "alerts.csv")
                    reference.rename(output / "run.json")
                    (output / "coverage.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n",
                                                          encoding="utf-8")
            info["status"] = "completed"
    except (OSError, ValueError, RuntimeError, RunError, KeyError, struct.error) as error:
        info["error"] = str(error)
        raise RunError(f"{error}\nОтчёт прогона {output / 'technical_report.md'}") from error
    except KeyboardInterrupt:
        info["status"] = "interrupted"
        info["error"] = "Пользователь остановил обработку."
        raise
    finally:
        write_report(output, info)
        write_performance(output, info, profiler.report())
    return info["coverage"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Офлайн-проверка PCAP или PCAPNG сохранённой IDS.")
    parser.add_argument("--input", type=Path, required=True, help="Запись PCAP или PCAPNG")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог результатов")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1), help="Число потоков CPU для IDS")
    if os.name == "nt":
        java = RUNTIME / "corretto8/jdk1.8.0_514/bin/java.exe"
        cfm = RUNTIME / CFM_BUILD / "build/install/CICFlowMeter"
        wireshark = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Wireshark"
    else:
        java = Path(shutil.which("java") or "/usr/bin/java")
        cfm = RUNTIME / "cicflowmeter"
        wireshark = Path(shutil.which("capinfos") or "/usr/bin/capinfos").parent
    parser.add_argument("--java", type=Path, default=java)
    parser.add_argument("--cicflowmeter-dir", type=Path, default=cfm)
    parser.add_argument("--wireshark-dir", type=Path, default=wireshark)
    parser.add_argument("--modbus-clients", type=Path, help="Профиль разрешённых клиентов для защищаемых контроллеров")
    parser.add_argument("--vertical-scan", action=argparse.BooleanOptionalAction, default=True,
                        help="Проверка вертикального сканирования. По умолчанию включена.")
    parser.add_argument("--scan-min-ports", type=int, help="Порог числа предыдущих портов для вертикального сканирования")
    parser.add_argument("--windows-profile", action="store_true", help="Дополнительная оценка IPv4 TCP для профиля Windows")
    parser.add_argument("--ipv6", action="store_true", help="Выгружать также потоки прямого IPv6 TCP и UDP")
    parser.add_argument("--ipv6-dns", action="store_true", help="Включить IPv6 и экспериментальную оценку DNS-повторов")
    parser.add_argument("--botnet-service-context", action="store_true",
                        help="Экспериментальная оценка DNS, SMTP и HTTP по истории сетевой активности")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs должен быть положительным числом")
    if args.scan_min_ports is not None and not 1 <= args.scan_min_ports <= 65535:
        parser.error("--scan-min-ports должен быть от 1 до 65535")
    for name in ("java", "cicflowmeter_dir", "wireshark_dir", "modbus_clients"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    try:
        coverage = run(args)
    except (OSError, RunError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Обработка остановлена.", file=sys.stderr)
        return 130
    print(f"Оценено {coverage['flows_classified']:,} из {coverage['flows_exported']:,} потоков. "
          f"Тревог {coverage['alerts']:,}.")
    print(args.output.resolve() / "alerts.csv")
    print(args.output.resolve() / "performance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
