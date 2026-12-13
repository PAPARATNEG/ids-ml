import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
import unittest
from unittest.mock import patch

from ids_capture import Fragment
from ids_live_spool import fragment_record, main, queued_fragments, write_record
from run_ids import RunError


class LiveSpoolTest(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.captures = self.root / "pcap"
        self.captures.mkdir()
        self.status = {"capture": {}, "peak_queue_depth": 0}

    def test_reads_announced_files_in_sequence_and_ignores_open_file(self):
        files = [self.captures / name for name in ("b.pcap", "a.pcap", "current.pcapng")]
        for path in files:
            path.write_bytes(b"capture")
        for index, path in enumerate(files[:2], 1):
            fragment_record(self.root, index, Fragment(path))
        write_record(self.root / "end.json", {"count": 2, "status": "completed",
                                               "capture": {"packets_written": 5}})
        result = list(queued_fragments(self.root, self.status, timeout=1))
        self.assertEqual([fragment.path for fragment in result], files[:2])
        self.assertEqual(self.status["peak_queue_depth"], 2)
        self.assertEqual(self.status["capture"]["packets_written"], 5)

    def test_fails_if_announced_file_changes(self):
        path = self.captures / "part.pcap"
        path.write_bytes(b"capture")
        fragment_record(self.root, 1, Fragment(path))
        path.write_bytes(b"changed capture")
        with self.assertRaisesRegex(RunError, "изменился"):
            next(queued_fragments(self.root, self.status, timeout=1))

    def test_rejects_filename_outside_capture_directory(self):
        write_record(self.root / "000001.json", {"name": "../part.pcap", "size": 7, "ready_ns": time_ns()})
        with self.assertRaisesRegex(RunError, "Некорректная запись очереди"):
            next(queued_fragments(self.root, self.status, timeout=1))

    def test_producer_error_survives_queue_drain(self):
        write_record(self.root / "end.json", {"count": 0, "status": "failed", "error": "dumpcap failed"})
        self.assertEqual(list(queued_fragments(self.root, self.status, timeout=1)), [])
        self.assertEqual(self.status["producer_error"], "dumpcap failed")

    def test_missing_event_fails_instead_of_waiting_forever(self):
        with self.assertRaisesRegex(RunError, "не получен закрытый фрагмент 1"):
            next(queued_fragments(self.root, self.status, timeout=0))

    @unittest.skipUnless(os.name == "nt", "Windows capture CLI")
    def test_capture_default_and_explicit_override(self):
        with patch("ids_live_spool.require_file"), patch("ids_live_spool.run_host", return_value=0) as run:
            self.assertEqual(main(["--interface", "1"]), 0)
            self.assertEqual(run.call_args.args[0].idle_timeout_seconds, 15)
            self.assertEqual(main(["--interface", "1", "--idle-timeout-seconds", "30"]), 0)
            self.assertEqual(run.call_args.args[0].idle_timeout_seconds, 30)

    def test_replay_preserves_thirty_second_default(self):
        with patch("ids_live_spool.check_input"), patch("ids_live_spool.run_host", return_value=0) as run:
            self.assertEqual(main(["--replay", "part.pcap"]), 0)
            self.assertEqual(run.call_args.args[0].idle_timeout_seconds, 30)
