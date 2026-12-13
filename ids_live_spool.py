"""Передавать закрытые захваты с хоста в один сеанс IDS в Docker с сохранением состояния."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, perf_counter, sleep, time_ns
from uuid import uuid4

from ids_capture import Fragment, capture_fragments
from run_ids import PROJECT, RunError, check_input, require_file


INBOX = PROJECT / "docker-data/live"
RESULTS = PROJECT / "docker-data/runs"
POLL_SECONDS = 0.25
DEFAULT_CAPTURE_IDLE_SECONDS = 15
DEFAULT_REPLAY_IDLE_SECONDS = 30


def write_record(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def read_record(path):
    with path.open(encoding="utf-8") as stream:
        record = json.load(stream)
    if not isinstance(record, dict):
        raise RunError(f"Некорректная запись очереди {path.name}.")
    return record


def session_metadata(directory):
    record = read_record(directory / "session.json")
    if record.get("version") != 1 or record.get("source") not in {"live", "replay"}:
        raise RunError("Неподдерживаемый формат очереди IDS.")
    if record["source"] == "live" and not isinstance(record.get("interface"), str):
        raise RunError("В очереди живого захвата отсутствует идентификатор интерфейса.")
    return record


def fragment_record(directory, sequence, fragment):
    path = check_input(fragment.path)
    if path.parent.resolve() != (directory / "pcap").resolve() or path.is_symlink():
        raise RunError(f"Фрагмент расположен вне каталога очереди. {path.name}")
    age = 0 if fragment.ready_at is None else max(0, perf_counter() - fragment.ready_at)
    write_record(directory / f"{sequence:06d}.json",
                 {"name": path.name, "size": path.stat().st_size,
                  "ready_ns": time_ns() - int(age * 1_000_000_000)})


def queued_fragments(directory, status, timeout):
    """Дождаться дескрипторов по порядку и открыть только подтверждённые файлы."""
    cursor = 1
    announced = 0
    deadline = monotonic() + timeout
    end = directory / "end.json"
    capture_dir = directory / "pcap"
    while True:
        marker = directory / f"{cursor:06d}.json"
        terminal = read_record(end) if end.is_file() else None
        if terminal is not None:
            count = terminal.get("count")
            if type(count) is not int or count < cursor - 1:
                raise RunError("Итоговое число фрагментов в очереди не совпадает с опубликованными.")
            if count == cursor - 1:
                if marker.is_file() or terminal.get("status") not in {"completed", "interrupted", "failed"}:
                    raise RunError("Некорректное завершение очереди фрагментов IDS.")
                status["capture"].update(terminal.get("capture", {}))
                status["producer_status"] = terminal["status"]
                if terminal["status"] == "failed":
                    status["producer_error"] = terminal.get("error") or "Захват на хосте завершился ошибкой."
                return
        if marker.is_file():
            record = read_record(marker)
            name, size, ready_ns = (record.get(field) for field in ("name", "size", "ready_ns"))
            if (not isinstance(name, str) or name in {"", ".", ".."} or "/" in name or "\\" in name
                    or type(size) is not int or size <= 0 or type(ready_ns) is not int or ready_ns <= 0):
                raise RunError(f"Некорректная запись очереди {marker.name}.")
            path = capture_dir / name
            if path.is_symlink() or check_input(path).stat().st_size != size:
                raise RunError(f"Закрытый фрагмент изменился. {name}")
            announced = max(announced, cursor)
            while (directory / f"{announced + 1:06d}.json").is_file():
                announced += 1
            status["peak_queue_depth"] = max(status["peak_queue_depth"], announced - cursor + 1)
            ready_at = perf_counter() - max(0, time_ns() - ready_ns) / 1e9
            yield Fragment(path, ready_at)
            cursor += 1
            deadline = monotonic() + timeout
        elif monotonic() >= deadline:
            raise RunError(f"За {timeout:g} с не получен закрытый фрагмент {cursor}. Проверьте процесс Windows.")
        else:
            sleep(POLL_SECONDS)


def copy_replay(paths, directory, interval):
    capture_dir = directory / "pcap"
    capture_dir.mkdir()
    for index, source in enumerate(paths, 1):
        if index > 1:
            sleep(interval)
        path = capture_dir / f"part_{index:06d}{source.suffix.lower()}"
        pending = path.with_suffix(".tmp")
        shutil.copyfile(source, pending)
        pending.replace(path)
        yield Fragment(path, perf_counter())
    # После последнего файла сохраняем паузу, как в живом сеансе.
    sleep(interval)


def publish(args, directory, waiter):
    stats = {"capture": {}, "peak_queue_depth": 0}
    if args.replay is not None:
        fragments = copy_replay(args.replay, directory, args.interval)
    else:
        fragments = capture_fragments(args, args.dumpcap, directory, stats, drain_on_interrupt=True)

    count = 0
    failure = None
    state = "completed"
    try:
        with closing(fragments):
            for fragment in fragments:
                if waiter.poll() is not None:
                    raise RunError("Контейнер обработки завершился до закрытия очереди.")
                fragment_record(directory, count + 1, fragment)
                count += 1
        if stats["capture"].get("interrupted"):
            state = "interrupted"
    except KeyboardInterrupt:
        state = "interrupted"
    except (OSError, RunError, subprocess.SubprocessError) as error:
        state, failure = "failed", str(error)
    finally:
        terminal = {"count": count, "status": state, "capture": stats["capture"], "error": failure}
        write_record(directory / "end.json", terminal)
    return terminal


def run_host(args):
    docker = ["docker", "--context", args.context]
    compose = [*docker, "compose", "-p", args.project]
    for file in ("compose.yaml", "compose.live.yaml"):
        compose += ["-f", file]
    env = {**os.environ, "IDS_DASHBOARD_PORT": str(args.dashboard_port)}
    subprocess.run([*compose, "up", "-d", "--no-build", "--wait", "dashboard"], cwd=PROJECT, env=env, check=True)
    session = f"docker_live_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    directory = INBOX / session
    directory.mkdir(parents=True)
    (directory / "logs").mkdir()
    capture = {}
    source = "replay" if args.replay is not None else "live"
    if source == "live":
        capture.update(fragment_seconds=args.fragment_seconds, duration_limit_seconds=args.duration_seconds,
                       max_fragments=args.max_fragments, filter=args.capture_filter)
    write_record(directory / "session.json", {"version": 1, "source": source, "interface": args.interface,
                                                "capture": capture})
    timeout = max(args.interval, args.fragment_seconds) + 120
    subprocess.run([*compose, "run", "--detach", "--name", session, "live",
                    "--spool", f"/inbox/{session}", "--output", f"/results/{session}",
                    "--spool-timeout-seconds", str(timeout),
                    "--idle-timeout-seconds", str(args.idle_timeout_seconds)],
                   cwd=PROJECT, env=env, check=True)
    print(f"Панель http://127.0.0.1:{args.dashboard_port}/ · выберите {session}", flush=True)
    print(f"Вход {directory}\nРезультаты {RESULTS / session}", flush=True)
    with subprocess.Popen([*docker, "wait", session], stdout=subprocess.PIPE, text=True) as waiter:
        terminal = publish(args, directory, waiter)
        output, _ = waiter.communicate()
    if waiter.returncode:
        raise RunError(f"Docker не подтвердил завершение контейнера {session}.")
    if output.strip() != "0":
        subprocess.run([*docker, "logs", "--tail", "30", session], check=False)
    subprocess.run([*docker, "rm", session], check=True, stdout=subprocess.DEVNULL)
    if terminal["error"]:
        raise RunError(terminal["error"])
    if output.strip() != "0":
        raise RunError(f"Потоковый анализ завершился с кодом {output.strip()}. См. результаты {session}.")
    return 130 if terminal["status"] == "interrupted" else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Запустить потоковый IDS в Docker с очередью файлов Windows.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--interface", type=int, help="Номер интерфейса из dumpcap -D")
    source.add_argument("--replay", type=Path, nargs="+", help="Подать закрытые PCAP в указанном порядке")
    parser.add_argument("--context", default="desktop-linux", help="Контекст Docker")
    parser.add_argument("--project", default="ids-ml", help="Имя проекта Docker Compose")
    parser.add_argument("--dashboard-port", type=int, default=8000)
    parser.add_argument("--fragment-seconds", type=int, default=5)
    parser.add_argument("--duration-seconds", type=int, default=120)
    parser.add_argument("--max-fragments", type=int, default=128)
    parser.add_argument("--capture-filter", help="Необязательный фильтр захвата BPF")
    parser.add_argument("--idle-timeout-seconds", type=int,
                        help=f"Тайм-аут потока в секундах. Захват {DEFAULT_CAPTURE_IDLE_SECONDS}, "
                             f"воспроизведение {DEFAULT_REPLAY_IDLE_SECONDS}.")
    parser.add_argument("--interval", type=int, default=2, help="Пауза между файлами при --replay")
    args = parser.parse_args(argv)
    if args.idle_timeout_seconds is None:
        args.idle_timeout_seconds = (
            DEFAULT_CAPTURE_IDLE_SECONDS if args.interface is not None else DEFAULT_REPLAY_IDLE_SECONDS
        )
    if (min(args.fragment_seconds, args.duration_seconds, args.max_fragments, args.idle_timeout_seconds) < 1
            or args.interval < 0 or not 1 <= args.dashboard_port <= 65535):
        parser.error("Проверьте длительности, число фрагментов, интервал и порт панели.")
    if args.interface is not None and (os.name != "nt" or args.interface < 1):
        parser.error("--interface принимает положительный номер интерфейса Windows.")
    if args.capture_filter and args.interface is None:
        parser.error("Для --capture-filter нужен --interface.")
    try:
        if args.replay is None:
            args.interface = str(args.interface)
            wireshark = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Wireshark"
            args.dumpcap = require_file(wireshark / "dumpcap.exe", "Wireshark dumpcap")
        else:
            args.replay = [check_input(path.resolve()) for path in args.replay]
        return run_host(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RunError, subprocess.SubprocessError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
