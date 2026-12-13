"""Измерить время и ресурсы дерева процессов офлайн-анализа IDS."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import threading
from time import perf_counter

import psutil


class _ProcessTimes:
    """Сохранить дескриптор Windows для чтения времени CPU после выхода процесса."""

    def __init__(self):
        self.api = None
        if os.name == "nt":
            self.api = ctypes.WinDLL("kernel32", use_last_error=True)
            self.api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            self.api.OpenProcess.restype = wintypes.HANDLE
            self.api.GetProcessTimes.argtypes = (wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4))
            self.api.GetProcessTimes.restype = wintypes.BOOL
            self.api.CloseHandle.argtypes = (wintypes.HANDLE,)
            self.api.CloseHandle.restype = wintypes.BOOL

    def open(self, pid):
        return self.api.OpenProcess(0x1000, False, pid) if self.api else None

    def seconds(self, handle):
        if not handle:
            return None
        times = [wintypes.FILETIME() for _ in range(4)]
        if not self.api.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            return None
        return sum((value.dwHighDateTime << 32) + value.dwLowDateTime for value in times[2:]) * 1e-7

    def close(self, handle):
        if handle:
            self.api.CloseHandle(handle)


@dataclass
class _Process:
    name: str
    handle: int | None
    previous_cpu: float = 0.0


@dataclass
class _Measurements:
    wall_seconds: float = 0.0
    cpu_by_process: dict[str, float] = field(default_factory=dict)
    peak_rss_bytes: int = 0
    max_processes_sampled: int = 0
    rss_samples: int = 0
    cpu_samples_without_exit_accounting: set[str] = field(default_factory=set)
    status: str = "completed"

    def add_cpu(self, name, seconds):
        self.cpu_by_process[name] = self.cpu_by_process.get(name, 0.0) + seconds

    def add_memory(self, rss_bytes, process_count):
        if process_count:
            self.rss_samples += 1
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss_bytes)
            self.max_processes_sampled = max(self.max_processes_sampled, process_count)

    def report(self, logical_cpus):
        consumed = sum(self.cpu_by_process.values())
        return {
            "status": self.status,
            "wall_seconds": self.wall_seconds,
            "cpu_seconds": consumed,
            "mean_cpu_percent_of_host": 100 * consumed / (self.wall_seconds * logical_cpus) if self.wall_seconds else None,
            "cpu_seconds_by_executable": self.cpu_by_process,
            "peak_rss_bytes": self.peak_rss_bytes if self.rss_samples else None,
            "rss_samples": self.rss_samples,
            "max_processes_sampled": self.max_processes_sampled,
            "cpu_sampled_executables": sorted(self.cpu_samples_without_exit_accounting),
        }


class RunProfiler:
    def __init__(self, interval_seconds=0.05):
        self.interval_seconds = interval_seconds
        self.logical_cpus = psutil.cpu_count(logical=True) or 1
        self._root = psutil.Process()
        self._clock = _ProcessTimes()
        self._tracked = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_periodically, daemon=True)
        self._total = _Measurements()
        self._current = None
        self._stages = {}

    def _active_measurements(self):
        return (self._total,) if self._current is None else (self._total, self._current)

    def _track(self, pid, name):
        if pid not in self._tracked:
            self._tracked[pid] = _Process(name, self._clock.open(pid))

    def _sample(self, *, baseline=False):
        try:
            live = {proc.pid: proc for proc in (self._root, *self._root.children(recursive=True))}
        except psutil.Error:
            live = {self._root.pid: self._root}
        measurements = self._active_measurements()
        rss_bytes, rss_processes = 0, 0
        for pid, proc in live.items():
            try:
                if pid not in self._tracked:
                    self._track(pid, proc.name())
                rss_bytes += proc.memory_info().rss
                rss_processes += 1
            except psutil.Error:
                continue

        for pid, tracked in list(self._tracked.items()):
            observed = self._clock.seconds(tracked.handle)
            if observed is None:
                for values in measurements:
                    values.cpu_samples_without_exit_accounting.add(tracked.name)
                if pid in live:
                    try:
                        cpu = live[pid].cpu_times()
                        observed = cpu.user + cpu.system
                    except psutil.Error:
                        pass
            if observed is not None:
                delta = observed - tracked.previous_cpu
                tracked.previous_cpu = observed
                if not baseline:
                    for values in measurements:
                        values.add_cpu(tracked.name, max(0.0, delta))
            # Сохранённый дескриптор даёт суммарное время CPU даже после выхода дочернего процесса.
            if pid not in live:
                self._clock.close(tracked.handle)
                del self._tracked[pid]
        for values in measurements:
            values.add_memory(rss_bytes, rss_processes)

    def _sample_periodically(self):
        while not self._stop.wait(self.interval_seconds):
            with self._lock:
                self._sample()

    def __enter__(self):
        self._started = perf_counter()
        self._sample(baseline=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, *_):
        self._stop.set()
        self._thread.join()
        self._sample()
        self._total.wall_seconds = perf_counter() - self._started
        if exc_type is not None:
            self._total.status = "failed"
        for tracked in self._tracked.values():
            self._clock.close(tracked.handle)
        self._tracked.clear()

    @contextmanager
    def stage(self, name):
        with self._lock:
            self._sample()
            self._current = self._stages[name] = _Measurements()
            started = perf_counter()
        try:
            yield
        except BaseException:
            self._current.status = "failed"
            raise
        finally:
            with self._lock:
                self._sample()
                self._current.wall_seconds = perf_counter() - started
                self._current = None

    def run_process(self, command, *, capture_output=False, **kwargs):
        if capture_output:
            kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with self._lock:
            process = subprocess.Popen(command, **kwargs)
            self._track(process.pid, Path(command[0]).name)
        with process:
            try:
                with self._lock:
                    self._sample()
                stdout, stderr = process.communicate()
            except BaseException:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                raise
            finally:
                with self._lock:
                    self._sample()
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def report(self):
        return {
            "logical_cpu_count": self.logical_cpus,
            "rss_sample_interval_seconds": self.interval_seconds,
            "total": self._total.report(self.logical_cpus),
            "stages": {name: values.report(self.logical_cpus) for name, values in self._stages.items()},
        }
