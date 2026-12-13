"""Запустить локальную панель IDS с доступом на чтение."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from ids_dashboard_data import RunStore


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "dashboard"
NO_STORE = {"Cache-Control": "no-store"}


def create_app(runs_dir: Path = ROOT / "runs"):
    app = FastAPI(title="IDS — мониторинг сети", docs_url=None, redoc_url=None)
    store = RunStore(runs_dir)
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(ASSETS / "index.html", headers=NO_STORE)

    @app.get("/api/runs")
    def runs():
        return JSONResponse({"runs": [run.public() for run in store.discover()]}, headers=NO_STORE)

    @app.get("/api/runs/{run_id}")
    def snapshot(run_id: str, address: Annotated[str, Query(max_length=128)] = "",
                 port: Annotated[int | None, Query(ge=0, le=65535)] = None,
                 detector: Annotated[str, Query(max_length=64)] = "",
                 page: Annotated[int, Query(ge=1)] = 1, page_size: Annotated[int, Query(ge=1, le=100)] = 20):
        run = store.locate(run_id)
        if run is None:
            raise HTTPException(404, "Прогон не найден")
        result = store.snapshot(run, address=address, port=port, detector=detector, page=page, page_size=page_size)
        return JSONResponse(result, headers=NO_STORE)

    return app


app = create_app()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальная панель мониторинга IDS.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Каталог прогонов IDS")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес привязки панели")
    parser.add_argument("--port", type=int, default=8000, help="Локальный порт панели")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port должен быть в диапазоне 1–65535")
    uvicorn.run(create_app(args.runs_dir), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
