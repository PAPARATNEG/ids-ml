import os
from pathlib import Path
import unittest

import psutil

from ids_performance import RunProfiler


class PerformanceTest(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows process exit accounting")
    def test_child_cpu_is_recorded_after_exit_between_samples(self):
        executable = psutil.Process().exe()
        code = "from time import process_time\nend = process_time() + 0.2\nwhile process_time() < end:\n    pass\n"
        # Большой интервал заставляет профилировщик читать итоговое время CPU через сохранённый дескриптор.
        with RunProfiler(interval_seconds=60) as profiler:
            with profiler.stage("classification"):
                result = profiler.run_process([executable, "-c", code], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = profiler.report()
        stage = report["stages"]["classification"]
        total = report["total"]
        self.assertGreaterEqual(stage["cpu_seconds_by_executable"][Path(executable).name], 0.18)
        self.assertEqual(stage["cpu_sampled_executables"], [])
        self.assertGreaterEqual(stage["max_processes_sampled"], 2)
        self.assertGreaterEqual(total["cpu_seconds"], stage["cpu_seconds"])
        self.assertGreaterEqual(total["peak_rss_bytes"], stage["peak_rss_bytes"])
        self.assertAlmostEqual(total["mean_cpu_percent_of_host"],
                               100 * total["cpu_seconds"] / total["wall_seconds"] / report["logical_cpu_count"])
