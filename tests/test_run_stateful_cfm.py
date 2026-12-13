from contextlib import contextmanager
import csv
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
from queue import Queue
import struct
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from run_ids import RunError
from run_stateful_cfm import FLOW_FILENAME, build_worker, local_tools


CAPTURE_HEADER = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
CAPTURE_START = 1_700_000_000


def write_udp_capture(path, packets):
    ethernet_ipv4 = bytes.fromhex("0200000000020200000000010800"
                                   "4500001d0001000040110000c0000201c0000202")
    records = [CAPTURE_HEADER]
    for offset_seconds, port in packets:
        frame = ethernet_ipv4 + struct.pack("!HHHH", 49152, port, 9, 0) + b"x"
        records.extend((struct.pack("<IIII", CAPTURE_START + offset_seconds, 0, len(frame), len(frame)), frame))
    path.write_bytes(b"".join(records))


@unittest.skipUnless(os.name == "nt", "Windows capture file sharing")
class StatefulCaptureTest(unittest.TestCase):
    @contextmanager
    def worker(self, idle_timeout_seconds=0):
        try:
            tools = local_tools()
        except RunError as error:
            self.skipTest(str(error))

        with TemporaryDirectory() as temp:
            work = Path(temp).resolve()
            with build_worker(work, tools, work / "javac.log", idle_timeout_seconds=idle_timeout_seconds) as (
                    command, mapped, env):
                with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as process:
                    notices = Queue()
                    reader = Thread(target=self.read_notices, args=(process.stdout, notices), daemon=True)
                    reader.start()
                    try:
                        yield work, mapped, process, notices
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait()
                        reader.join()

    def test_java_releases_fragment_while_waiting_for_more_input(self):
        with self.worker() as (work, mapped, process, notices):
            fragment = work / "part_001.pcap"
            fragment.write_bytes(CAPTURE_HEADER)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                           wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
            kernel.CreateFileW.restype = wintypes.HANDLE
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.CloseHandle.restype = wintypes.BOOL

            self.exchange(process, notices, mapped / fragment.name, "FRAGMENT part_001.pcap packets=0")
            self.assertIsNone(process.poll(), "Java must still be waiting for input")

            # Эти флаги открывают существующий файл для монопольного чтения.
            handle = kernel.CreateFileW(str(fragment), 0x80000000, 0, None, 3, 0x80, None)
            if handle == ctypes.c_void_p(-1).value:
                self.fail(f"PCAP is still unavailable for exclusive read: "
                          f"{ctypes.WinError(ctypes.get_last_error())}")
            self.assertTrue(kernel.CloseHandle(handle))

            process.stdin.close()
            self.assertEqual(notices.get(timeout=10), "END remaining_flows=0")
            self.assertEqual(process.wait(timeout=10), 0)

    def test_idle_flows_are_exported_during_the_session(self):
        with self.worker(idle_timeout_seconds=30) as (work, mapped, process, notices):
            part = work / "part_001.pcap"
            write_udp_capture(part, [(0, 40000), (1, 40000), (20, 40001)])
            tail = work / "part_002.pcap"
            write_udp_capture(tail, [(40, 40001), (50, 40000), (51, 40000), (82, 40000)])
            output = work / "out" / FLOW_FILENAME
            start_us = CAPTURE_START * 1_000_000

            self.exchange(process, notices, mapped / part.name, "FRAGMENT part_001.pcap packets=3")
            for offset_us, expired in [(30_999_999, 0), (31_000_000, 1), (32_000_000, 0)]:
                clock = start_us + offset_us
                self.exchange(process, notices, f"ADVANCE {clock}",
                              f"ADVANCED time_us={clock} expired_flows={expired}")
                if offset_us < 31_000_000:
                    self.assertFalse(output.exists())
            self.assertIsNone(process.poll())
            self.assertEqual(self.read_flows(output), [(40000, 1_000_000, 2)])

            self.exchange(process, notices, mapped / tail.name, "FRAGMENT part_002.pcap packets=4")
            expected = [(40000, 1_000_000, 2), (40000, 1_000_000, 2), (40001, 20_000_000, 2)]
            self.assertEqual(self.read_flows(output), expected)

            clock = start_us + 112_000_000
            self.exchange(process, notices, f"ADVANCE {clock}", f"ADVANCED time_us={clock} expired_flows=1")
            expected.append((40000, 0, 1))
            self.assertEqual(self.read_flows(output), expected)
            process.stdin.close()
            self.assertEqual(notices.get(timeout=10), "END remaining_flows=0")
            self.assertEqual(process.wait(timeout=10), 0)
            self.assertEqual(self.read_flows(output), expected)

    def exchange(self, process, notices, request, response):
        process.stdin.write(f"{request}\n")
        process.stdin.flush()
        self.assertEqual(notices.get(timeout=15), response)

    @staticmethod
    def read_flows(path):
        with path.open(newline="", encoding="utf-8") as stream:
            return [(int(row["Dst Port"]), int(row["Flow Duration"]), int(row["Total Fwd Packet"]))
                    for row in csv.DictReader(stream)]

    @staticmethod
    def read_notices(stdout, notices):
        for line in stdout:
            if line.startswith(("FRAGMENT ", "ADVANCED ", "END ")):
                notices.put(line.strip())
        notices.put(None)
