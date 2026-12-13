"""Выделить потоки из последовательности закрытых захватов в одной JVM CICFlowMeter."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from run_ids import (
    CFM_BUILD,
    PROJECT,
    RUNTIME,
    RunError,
    Tools,
    ascii_path,
    capture_info,
    check_input,
    prepare_pcap,
    require_file,
    run_command,
)


CFM_SOURCE = RUNTIME / CFM_BUILD / "src/main/java/cic/cs/unb/ca/jnetpcap/PacketReader.java"
FLOW_GENERATOR_SOURCE = CFM_SOURCE.with_name("FlowGenerator.java")
STATEFUL_SOURCE = PROJECT / "stateful_cfm/StatefulCmd.java"
IDLE_METHODS = STATEFUL_SOURCE.with_name("FlowGeneratorIdle.inc")
FLOW_FILENAME = "stateful_Flow.csv"


def local_tools() -> Tools:
    if sys.platform == "linux":
        library = RUNTIME / "cicflowmeter/lib"
        java_home = Path(os.environ.get("JAVA_HOME", "/opt/java/openjdk"))
        for path in (library / "native/libjnetpcap.so", library / "CICFlowMeter-4.0.jar",
                     library.parent / "stateful-classes/cic/cs/unb/ca/ifm/StatefulCmd.class"):
            require_file(path, "компонент потокового образа")
        wireshark = shutil.which("capinfos")
        if wireshark is None:
            raise RunError("Не найден capinfos.")
        return Tools(Path(wireshark), Path(wireshark).with_name("editcap"),
                     require_file(java_home / "bin/java", "Java"), library)
    if os.name != "nt":
        raise RunError("Потоковый CICFlowMeter поддерживается в Windows и Linux.")
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    npcap = system32 / "Npcap"
    require_file(npcap / "wpcap.dll", "Npcap")
    require_file(npcap / "Packet.dll", "драйверный компонент Npcap")
    wireshark = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Wireshark"
    java = require_file(RUNTIME / "corretto8/jdk1.8.0_514/bin/java.exe", "Java").resolve()
    require_file(java.with_name("javac.exe"), "компилятор Java")
    library = (RUNTIME / CFM_BUILD / "build/install/CICFlowMeter/lib").resolve()
    if not (library / "native").is_dir():
        raise RunError(f"Не найден каталог нативных библиотек CICFlowMeter {library / 'native'}")
    require_file(library / "CICFlowMeter-4.0.jar", "CICFlowMeter")
    require_file(CFM_SOURCE, "исходник PacketReader.java")
    require_file(FLOW_GENERATOR_SOURCE, "исходник FlowGenerator.java")
    return Tools(require_file(wireshark / "capinfos.exe", "capinfos"), wireshark / "editcap.exe",
                 java, library, npcap, require_file(system32 / "subst.exe", "subst"))


def write_closeable_reader(destination: Path, source_path: Path = CFM_SOURCE) -> None:
    source = source_path.read_text(encoding="utf-8")
    declaration = "public class PacketReader {"
    if source.count(declaration) != 1 or source.count("private Pcap pcapReader;") != 1:
        raise RunError(f"Не удалось применить изменение к установленному исходнику {source_path}")
    closeable = """public class PacketReader implements AutoCloseable {

    @Override
    public void close() {
        Pcap handle = pcapReader;
        pcapReader = null;
        if (handle != null) {
            handle.close();
        }
    }
"""
    destination.write_text(source.replace(declaration, closeable, 1), encoding="utf-8")


def write_idle_generator(destination: Path, source_path: Path = FLOW_GENERATOR_SOURCE) -> None:
    source = source_path.read_text(encoding="utf-8")
    declaration = "    public void addPacket(BasicPacketInfo packet) {"
    if source.count(declaration) != 1 or "expireIdleFlows(" in source:
        raise RunError(f"Не удалось применить изменение к установленному исходнику {source_path}")
    methods = IDLE_METHODS.read_text(encoding="utf-8").rstrip()
    destination.write_text(source.replace(declaration, methods + "\n\n" + declaration, 1), encoding="utf-8")


@contextmanager
def build_worker(work: Path, tools: Tools, compile_log: Path, *, idle_timeout_seconds: int = 0,
                 execute=subprocess.run):
    """Сохранить скомпилированные классы и временные ASCII-пути на время работы JVM."""
    if sys.platform == "linux":
        native = tools.library / "native"
        classes = tools.library.parent / "stateful-classes"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(native), env.get("LD_LIBRARY_PATH"))))
        classpath = os.pathsep.join((str(classes), str(tools.library / "*")))
        command = [tools.java, "-Xmx4g", f"-Djava.library.path={native}", "-cp", classpath,
                   "cic.cs.unb.ca.ifm.StatefulCmd", work / "out", str(idle_timeout_seconds)]
        yield command, work, env
        return
    write_closeable_reader(work / "PacketReader.java")
    write_idle_generator(work / "FlowGenerator.java")
    (work / "classes").mkdir()
    runtime = RUNTIME.resolve()
    mappings = {}
    try:
        java = ascii_path(tools.java, runtime, tools.subst, mappings, execute=execute)
        library = ascii_path(tools.library, runtime, tools.subst, mappings, execute=execute)
        worker_source = ascii_path(STATEFUL_SOURCE, PROJECT, tools.subst, mappings, execute=execute)
        mapped = ascii_path(work, work, tools.subst, mappings, execute=execute)
        classes = mapped / "classes"
        run_command([java.with_name("javac.exe"), "-encoding", "UTF-8", "-cp", str(library / "*"),
                     "-d", classes, mapped / "PacketReader.java", mapped / "FlowGenerator.java", worker_source],
                    compile_log, "сборка CICFlowMeter", execute=execute)

        env = os.environ.copy()
        env["PATH"] = str(tools.npcap) + os.pathsep + env.get("PATH", "")
        # Загружаем изменённые классы раньше классов из штатного JAR CICFlowMeter.
        classpath = os.pathsep.join((str(classes), str(library / "*")))
        command = [java, "-Xmx4g", f"-Djava.library.path={library / 'native'}", "-cp", classpath,
                   "cic.cs.unb.ca.ifm.StatefulCmd", mapped / "out", str(idle_timeout_seconds)]
        yield command, mapped, env
    finally:
        for drive in reversed(list(mappings.values())):
            try:
                subprocess.run([tools.subst, drive.drive, "/D"], check=True, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                print(f"Не удалось отключить временный диск {drive.drive}", file=sys.stderr)


def extract(inputs: list[Path], output: Path, *, idle_timeout_seconds: int = 0) -> Path:
    sources = [check_input(path.resolve()) for path in inputs]
    tools = local_tools()
    output = output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RunError(f"Каталог результата уже существует. Укажите новый путь вместо {output}") from error
    logs = output / "logs"
    logs.mkdir()

    with TemporaryDirectory(prefix="work_", dir=output) as temp:
        work = Path(temp).resolve()
        expected = []
        for number, source in enumerate(sources, 1):
            part = f"part_{number:03d}.pcap"
            part_logs = logs / Path(part).stem
            part_logs.mkdir()
            capture = capture_info(source, tools.capinfos, part_logs / "capture.log")
            prepare_pcap(source, capture, work / part, tools, part_logs)
            expected.append((part, capture.packets))

        log = logs / "cicflowmeter.log"
        with build_worker(work, tools, logs / "javac.log", idle_timeout_seconds=idle_timeout_seconds) as (
                command, mapped, env):
            paths = "".join(f"{mapped / part}\n" for part, _ in expected).encode("utf-8")
            with log.open("wb") as stream:
                result = subprocess.run(command, cwd=PROJECT, env=env, input=paths,
                                        stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RunError(f"CICFlowMeter завершился с кодом {result.returncode}. Подробности в {log}")

        transcript = log.read_text(encoding="utf-8", errors="replace")
        observed = [(name, int(count)) for name, count in
                    re.findall(r"^FRAGMENT (part_\d+\.pcap) packets=(\d+)$", transcript, re.MULTILINE)]
        if observed != expected:
            raise RunError(f"Счётчики пакетов CICFlowMeter расходятся с проверкой фрагментов. См. {log}")
        if not re.search(r"^END remaining_flows=\d+$", transcript, re.MULTILINE):
            raise RunError(f"CICFlowMeter не подтвердил завершение сеанса. См. {log}")
        result_path = output / FLOW_FILENAME
        require_file(work / "out" / FLOW_FILENAME, "CSV потоков").rename(result_path)
    return result_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Сформировать потоки из последовательности закрытых PCAP или PCAPNG.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Закрытые фрагменты в порядке захвата")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог результатов")
    parser.add_argument("--idle-timeout-seconds", type=int, default=0,
                        help="Завершать поток после указанного числа секунд без пакетов, 0 отключает таймаут")
    args = parser.parse_args(argv)
    if args.idle_timeout_seconds < 0:
        parser.error("--idle-timeout-seconds должен быть неотрицательным")
    try:
        print(extract(args.input, args.output, idle_timeout_seconds=args.idle_timeout_seconds))
    except (OSError, RunError, ValueError, struct.error) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Обработка остановлена.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
