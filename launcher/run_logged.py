"""Запустить точку входа IDS с записью журнала после закрытия лаунчера."""

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import runpy
import sys
import traceback


if __name__ == "__main__":
    destination, entry, *arguments = sys.argv[1:]
    sys.argv = [entry, *arguments]
    sys.path.insert(0, str(Path(entry).parent))
    with open(destination, "a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            runpy.run_path(entry, run_name="__main__")
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)
