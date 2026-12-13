import argparse
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from ids_botnet_context import FLOW_FIELDS
from ids_iot_context import DIRECTION_FIELDS
from normalize_pcap_link import convert
import run_ids


class InputAndDependenciesTest(unittest.TestCase):
    def test_missing_and_empty_input(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "входная запись.pcapng"
            with self.assertRaisesRegex(run_ids.RunError, "Не найден входной файл"):
                run_ids.check_input(path)
            path.touch()
            with self.assertRaisesRegex(run_ids.RunError, "пуст"):
                run_ids.check_input(path)

    def test_requires_capture_extension(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "flows.csv"
            path.write_text("Protocol", encoding="utf-8")
            with self.assertRaisesRegex(run_ids.RunError, r"\.pcap или \.pcapng"):
                run_ids.check_input(path)

    def test_capture_info_reads_the_actual_container_and_packet_count(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "capture.log"

            def capinfos(command, output, _stage, **_kwargs):
                self.assertEqual(command[1:8], ["-t", "-E", "-c", "-M", "-T", "-r", Path("input.pcap")])
                output.write_text("запись.pcap\tpcapng\tether\t41\n", encoding="utf-8")

            with patch.object(run_ids, "run_command", side_effect=capinfos):
                self.assertEqual(run_ids.capture_info(Path("input.pcap"), Path("capinfos.exe"), log),
                                 run_ids.CaptureInfo("pcapng", "ether", 41))

    def test_packet_count_is_verified_after_pcapng_conversion(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, result = root / "input.pcapng", root / "capture.pcap"
            editcap = root / "editcap.exe"
            editcap.touch()
            tools = argparse.Namespace(editcap=editcap, capinfos=root / "capinfos.exe")
            with patch.object(run_ids, "run_command") as command, patch.object(
                    run_ids, "capture_info", return_value=run_ids.CaptureInfo("pcap", "ether", 40)):
                with self.assertRaisesRegex(run_ids.RunError, "число пакетов"):
                    run_ids.prepare_pcap(source, run_ids.CaptureInfo("pcapng", "ether", 41), result, tools, root)
                self.assertEqual(command.call_args.args[0], [editcap, "-F", "pcap", source, result])

    def test_linux_extractor_passes_paths_and_finds_native_libraries(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "рабочий файл.pcap"
            flows = root / "потоки"
            log = root / "cicflowmeter.log"
            tools = run_ids.Tools(root / "capinfos", root / "editcap", root / "java", root / "lib")
            native = tools.library / "native"
            log.write_text("capture.pcap is done. total 3 flows\n"
                           "Packet stats: Total=8,Valid=7,Discarded=1\n", encoding="utf-8")
            with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing/lib"}), patch.object(
                    run_ids, "run_command") as command, patch.object(run_ids, "ascii_path") as map_drive:
                stats = run_ids.extract_flows(source, flows, tools, 8, log)

            args = command.call_args.args[0]
            self.assertEqual(args[0], tools.java)
            self.assertIn(f"-Djava.library.path={native}", args)
            self.assertEqual(args[-2:], [source, flows])
            self.assertEqual(command.call_args.kwargs["env"]["LD_LIBRARY_PATH"],
                             os.pathsep.join((str(native), "/existing/lib")))
            map_drive.assert_not_called()
            self.assertEqual(stats, {"total": 8, "accepted": 7, "discarded": 1, "csv_lines": 3})

    def test_loopback_and_cooked_v2_wrappers_keep_timestamp_and_packet(self):
        payload = b"\x45" + bytes(19)
        cases = {(0, "<"): struct.pack("<I", 2), (0, ">"): struct.pack(">I", 2),
                 (108, "<"): struct.pack(">I", 2),
                 (276, "<"): b"\x08\x00" + bytes(18)}
        for (link, order), wrapper in cases.items():
            with self.subTest(link=link, order=order), TemporaryDirectory() as temp:
                source, destination = Path(temp) / "input.pcap", Path(temp) / "ethernet.pcap"
                header = struct.pack(order + "IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, link)
                length = len(payload) + len(wrapper)
                source.write_bytes(header + struct.pack(order + "IIII", 23, 42, length, length + 4) + wrapper + payload)

                self.assertEqual(convert(source, destination), 1)
                data = destination.read_bytes()
                self.assertEqual(struct.unpack_from(order + "I", data, 20), (1,))
                self.assertEqual(struct.unpack_from(order + "IIII", data, 24), (23, 42, 34, 38))
                self.assertEqual(data[40:], bytes(12) + b"\x08\x00" + payload)

    @unittest.skipUnless(os.name == "nt", "Windows drive mappings")
    def test_busy_drive_is_skipped_and_mapping_is_reused(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "каталог"
            root.mkdir()
            subst = Path("subst.exe")
            mappings = {}
            rejected, allowed = argparse.Namespace(returncode=1), argparse.Namespace(returncode=0)
            with patch("run_ids.subprocess.run", side_effect=[rejected, allowed]) as subprocess_run:
                result = run_ids.ascii_path(root / "capture.pcap", root, subst, mappings, execute=subprocess_run)
                self.assertEqual(result, Path(r"S:\capture.pcap"))
                self.assertEqual(run_ids.ascii_path(root / "flows", root, subst, mappings, execute=subprocess_run),
                                 Path(r"S:\flows"))
                self.assertEqual(subprocess_run.call_count, 2)


class CoverageTest(unittest.TestCase):
    def test_rows_accepted_by_specialists_are_counted(self):
        # Допускаем строку с конечными значениями и строки ветвей HTTP, MQTT, сканирования и ACK.
        # UDP-строка с неопределённой скоростью не попадает ни в одну ветвь.
        frame = pd.DataFrame({"Src IP": ["client"] * 6, "Dst IP": ["server"] * 6,
                              "Src Port": [45000] * 6, "Dst Port": [1234, 1234, 443, 1883, 5555, 5555],
                              "Protocol": [17, 17, 6, 6, 6, 6], "Timestamp": ["2020-01-01 10:00:00"] * 6})
        frame = frame.assign(**dict.fromkeys((*FLOW_FIELDS, *DIRECTION_FIELDS), 0))
        frame["Flow Bytes/s"] = [1, float("inf"), float("inf"), float("inf"), float("inf"), float("inf")]
        frame["Total Fwd Packet"] = 1
        frame["SYN Flag Count"] = [0, 0, 0, 0, 1, 0]
        frame["ACK Flag Count"] = [0, 0, 0, 0, 0, 1]
        columns = ["Protocol", "Flow Bytes/s"]
        self.assertEqual(run_ids.eligible_rows(frame, columns, scan_enabled=True).tolist(),
                         [True, False, True, True, True, True])
        self.assertEqual(run_ids.eligible_rows(frame, columns, scan_enabled=False).tolist(),
                         [True, False, True, True, False, True])


class OfflineRunTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "входная запись.pcap"
        self.source.write_bytes(b"pcap input")
        self.args = argparse.Namespace(input=self.source, output=self.root / "result", jobs=2, modbus_clients=None)
        self.tools = argparse.Namespace(capinfos=Path("capinfos.exe"))

    @staticmethod
    def extract(_pcap, destination, _tools, _packets, _log, **_kwargs):
        (destination / "capture.pcap_Flow.csv").write_text("Protocol\n6\n17\n", encoding="utf-8")
        return {"total": 8, "accepted": 7, "discarded": 1, "csv_lines": 3}

    @staticmethod
    def classify(_flows, destination, _jobs, _clients, _log, **_kwargs):
        destination.mkdir()
        (destination / "alerts.csv").write_text("row_index\n0\n", encoding="utf-8")
        (destination / "run.json").write_text('{"model_sha256": "fixture"}', encoding="utf-8")

    def test_writes_reports_and_removes_temporary_input(self):
        counts = {"flows_exported": 2, "flows_classified": 1, "flows_skipped": 1, "alerts": 1,
                  "alert_fraction": 1.0, "flows_by_protocol": {}}
        with patch.multiple(run_ids, check_tools=lambda _args: self.tools,
                            capture_info=lambda *_args, **_kwargs: run_ids.CaptureInfo("pcap", "ether", 8),
                            extract_flows=self.extract, classify=self.classify,
                            flow_coverage=lambda *_args: counts):
            report = run_ids.run(self.args)
        output = self.args.output
        self.assertEqual(report["packets_discarded"], 1)
        self.assertEqual(json.loads((output / "coverage.json").read_text(encoding="utf-8")), report)
        self.assertIn("Обработка завершена", (output / "technical_report.md").read_text(encoding="utf-8"))
        self.assertEqual((output / "alerts.csv").read_text(encoding="utf-8"), "row_index\n0\n")
        self.assertTrue((output / "run.json").is_file())
        self.assertFalse(list(output.glob("work_*")))
        self.assertEqual(self.source.read_bytes(), b"pcap input")
        performance = json.loads((output / "performance.json").read_text(encoding="utf-8"))
        self.assertEqual(performance["status"], "completed")
        self.assertEqual(performance["input_bytes"], len(b"pcap input"))
        self.assertEqual(performance["jobs"], 2)
        self.assertEqual(performance["counts"], {name: report[name] for name in performance["counts"]})
        self.assertEqual(list(performance["stages"]), ["capture_validation", "pcap_preparation",
                                                       "feature_extraction", "classification", "result_export"])
        self.assertGreater(performance["total"]["peak_rss_bytes"], 0)
        self.assertAlmostEqual(performance["throughput"]["exported_flows_per_second"],
                               2 / performance["total"]["wall_seconds"])
        self.assertAlmostEqual(performance["throughput"]["classification_flows_per_second"],
                               1 / performance["stages"]["classification"]["wall_seconds"])

    def test_existing_result_directory_is_preserved(self):
        self.args.output.mkdir()
        alerts = self.args.output / "alerts.csv"
        alerts.write_text("old", encoding="utf-8")
        with patch.object(run_ids, "check_tools", return_value=self.tools), patch.object(run_ids, "capture_info") as check:
            with self.assertRaisesRegex(run_ids.RunError, "уже существует"):
                run_ids.run(self.args)
        self.assertEqual(alerts.read_text(encoding="utf-8"), "old")
        check.assert_not_called()

    def test_stage_error_reports_failure_and_returns_nonzero(self):
        messages = io.StringIO()
        with patch.object(run_ids, "check_tools", return_value=self.tools), patch.object(
                run_ids, "capture_info", side_effect=run_ids.RunError("Сбой чтения пакетов")), redirect_stderr(messages):
            result = run_ids.main(["--input", str(self.source), "--output", str(self.args.output)])
        self.assertEqual(result, 1)
        self.assertIn("Сбой чтения пакетов", messages.getvalue())
        self.assertIn("Обработка прервана", (self.args.output / "technical_report.md").read_text(encoding="utf-8"))
        self.assertFalse((self.args.output / "alerts.csv").exists())
        performance = json.loads((self.args.output / "performance.json").read_text(encoding="utf-8"))
        self.assertEqual(performance["status"], "failed")
        self.assertEqual(performance["total"]["status"], "failed")
        self.assertEqual(list(performance["stages"]), ["capture_validation"])
        self.assertEqual(performance["stages"]["capture_validation"]["status"], "failed")
        self.assertIsNone(performance["counts"]["packets_recorded"])
        self.assertIsNone(performance["throughput"]["exported_flows_per_second"])

    def test_cancelled_capture_is_reported_as_interrupted(self):
        with patch.object(run_ids, "check_tools", return_value=self.tools), patch.object(
                run_ids, "capture_info", side_effect=KeyboardInterrupt), redirect_stderr(io.StringIO()):
            result = run_ids.main(["--input", str(self.source), "--output", str(self.args.output)])
        self.assertEqual(result, 130)
        performance = json.loads((self.args.output / "performance.json").read_text(encoding="utf-8"))
        self.assertEqual(performance["status"], "interrupted")

    def test_classifier_is_called_in_reuse_mode(self):
        policy = self.root / "clients.json"
        with patch.object(run_ids, "run_command") as execute:
            run_ids.classify(self.source, self.args.output, 2, policy, self.root / "ids.log")
        command = execute.call_args.args[0]
        self.assertEqual(command[command.index("--reuse") + 1], run_ids.PROJECT / run_ids.IDS_PATHS["reuse"])
        self.assertEqual(command[command.index("--modbus-clients") + 1], policy)
        self.assertIn("--without-labels", command)
        self.assertNotIn("--split-file", command)


if __name__ == "__main__":
    unittest.main()
