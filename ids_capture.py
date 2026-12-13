"""Захватывать и передавать файлы после подтверждения их закрытия через dumpcap в Windows."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
import re
import signal
import subprocess
from threading import Thread
from time import perf_counter

from run_ids import PROJECT, RunError, log_tail


CAPTURE_NAME = re.compile(r"part_\d+_\d+\.pcapng")
FRAGMENT_LIMIT_KIB = 65_536


def stop_capture(process):
    if process.poll() is None:
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()


@dataclass(frozen=True)
class Fragment:
    path: Path
    ready_at: float | None = None


def capture_stats(log):
    text = log_tail(log)
    written = re.search(r"Packets captured:\s*(\d+)", text)
    dropped = re.search(r"Packets received/dropped on interface .*?:\s*\d+/(\d+)", text)
    return {"packets_written": int(written[1]) if written else None,
            "packets_dropped": int(dropped[1]) if dropped else None}


def capture_fragments(args, dumpcap, output, stats, *, drain_on_interrupt=False):
    directory = output / "pcap"
    directory.mkdir()
    log = output / "logs/dumpcap.log"
    command = [dumpcap, "-i", args.interface, "-p", "-q", "-a", f"duration:{args.duration_seconds}",
               "-a", f"files:{args.max_fragments}", "-b", f"duration:{args.fragment_seconds}",
               "-b", f"filesize:{FRAGMENT_LIMIT_KIB}", "-b", "printname:stdout", "-w", directory / "part.pcapng"]
    if args.capture_filter:
        command.extend(("-f", args.capture_filter))
    pending = Queue()

    def collect(stdout):
        try:
            for line in stdout:
                name = Path(line.strip()).name
                if not CAPTURE_NAME.fullmatch(name):
                    raise RunError(f"Не удалось прочитать уведомление dumpcap. См. {log}")
                pending.put(Fragment(directory / name, perf_counter()))
                stats["peak_queue_depth"] = max(stats["peak_queue_depth"], pending.qsize())
            stats["capture"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
        except Exception as error:
            pending.put(error)
        finally:
            pending.put(None)

    with log.open("wb") as errors, subprocess.Popen(
            command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=errors, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) as process:
        stats["capture"]["started_utc"] = datetime.now(timezone.utc).isoformat()
        reader = Thread(target=collect, args=(process.stdout,), daemon=True)
        reader.start()
        try:
            print(f"Захват запущен на интерфейсе {args.interface}. Папка {output}", flush=True)
            interrupted = False
            while True:
                try:
                    item = pending.get(timeout=0.25)
                except Empty:
                    continue
                except KeyboardInterrupt:
                    if not drain_on_interrupt or interrupted:
                        raise
                    interrupted = True
                    stats["capture"]["interrupted"] = True
                    stop_capture(process)
                    continue
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
            if process.wait(timeout=10) and not interrupted:
                raise RunError(f"Захват завершился с кодом {process.returncode}. См. {log}")
        finally:
            stop_capture(process)
            reader.join()
            stats["capture"].update(capture_stats(log))
