import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ids_dashboard_data import RunStore


ALERT_HEADER = ("capture", "row_index", "Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port",
                "Protocol", "detectors", "decision_utc", "delay_ms")


class DashboardStoreTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = RunStore(self.root)

    def live_run(self, name, **report):
        run = self.root / name
        run.mkdir(parents=True)
        (run / "live_report.json").write_text(json.dumps(report), encoding="utf-8")
        return run

    def alerts(self, run, entries):
        with (run / "alerts.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(ALERT_HEADER)
            for index, port, detectors in entries:
                writer.writerow(("part", index, "2026-12-06 10:11:12", "192.0.2.1", 49152, "192.0.2.2",
                                 port, 6, detectors, "2026-12-06T10:11:19+00:00", 7000))

    def test_running_journals_refresh_and_skip_partial_line(self):
        run = self.live_run("ethernet", status="running", source="live", fragment_packets=0,
                            packets_discarded=0, fragments_processed=0, flows_exported=0, flows_classified=0,
                            flows_skipped=0, delay_basis="last_packet")
        self.alerts(run, [])
        (run / "fragments.csv").write_text("packets,discarded,flows,classified,alerts,through_us\n8,1,1,1,1,1796555890014184\n",
                                           encoding="utf-8")
        (run / "flow_decisions.csv").write_text("row_index,fragment,classified,detectors,delay_ms\n"
                                                "0,part,1,mqtt,6000\n1,part,0,,99000\n", encoding="utf-8")
        alert = "part,0,2026-12-06 10:11:12,192.0.2.1,49152,192.0.2.2,1883,6,mqtt,2026-12-06T10:11:19+00:00,7000"
        with (run / "alerts.csv").open("a", encoding="utf-8") as file:
            file.write(alert)
        record, = self.store.discover()
        incomplete = self.store.snapshot(record)
        self.assertEqual(incomplete["summary"]["packets"], 8)
        self.assertEqual(incomplete["summary"]["packets_discarded"], 1)
        self.assertEqual(incomplete["summary"]["fragments"], 1)
        self.assertEqual(incomplete["summary"]["flows"], 2)
        self.assertEqual(incomplete["summary"]["classified"], 1)
        self.assertEqual(incomplete["summary"]["skipped"], 1)
        self.assertEqual(incomplete["alerts"]["total"], 0)
        self.assertIsNone(incomplete["summary"]["packets_dropped"])

        with (run / "alerts.csv").open("a", encoding="utf-8") as file:
            file.write("\n")
        complete = self.store.snapshot(self.store.locate(record.key))
        self.assertEqual(complete["run"]["status"], "running")
        self.assertEqual(complete["alerts"]["total"], 1)
        self.assertEqual(complete["activity"]["points"][0]["alerts"], 1)
        self.assertEqual(complete["summary"]["max_delay_ms"], 6000)
        self.assertEqual(complete["summary"]["delay_basis"], "last_packet")

    def test_nested_run_combines_filters_and_pagination(self):
        replay = self.live_run("checks/mqtt_replay", status="completed", source="replay", flows_exported=4)
        self.alerts(replay, [(0, 1883, "mqtt|mqtt_novelty"), (1, 1883, "mqtt"),
                             (2, 502, "modbus"), (3, 1883, "mqtt")])
        record, = self.store.discover()
        filters = {"address": "192.0.2.2", "port": 1883, "detector": "mqtt", "page_size": 2}
        first = self.store.snapshot(record, **filters)["alerts"]
        second = self.store.snapshot(record, **filters, page=2)["alerts"]
        self.assertEqual(record.label, "checks/mqtt_replay")
        self.assertEqual(first["total"], 4)
        self.assertEqual(first["matched"], 3)
        self.assertEqual([row["row_index"] for row in first["rows"]], [3, 1])
        self.assertEqual([row["row_index"] for row in second["rows"]], [0])
        self.assertEqual(second["detectors"], ["modbus", "mqtt", "mqtt_novelty"])

    def test_offline_metric_counts_and_failed_run(self):
        offline = self.root / "offline"
        offline.mkdir()
        (offline / "technical_report.md").touch()
        (offline / "performance.json").write_text(json.dumps(
            {"status": "completed", "counts": {"packets_recorded": 57, "flows_exported": 5,
                                                "flows_classified": 4, "flows_skipped": 1},
             "total": {"wall_seconds": 2.25}}), encoding="utf-8")
        self.live_run("broken", status="failed", source="live", error="Ошибка чтения фрагмента")
        runs = {run.label: run for run in self.store.discover()}
        done = self.store.snapshot(runs["offline"])
        self.assertEqual(done["run"]["source"], "offline")
        self.assertEqual(done["summary"]["packets"], 57)
        self.assertEqual(done["summary"]["skipped"], 1)
        self.assertEqual(done["summary"]["elapsed_seconds"], 2.25)
        failed = self.store.snapshot(runs["broken"])
        self.assertEqual(failed["run"]["status"], "failed")
        self.assertEqual(failed["summary"]["error"], "Ошибка чтения фрагмента")
        self.assertIsNone(self.store.locate("unknown-run"))
