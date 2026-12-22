"""FastAPI server: serves the web dashboard and analyses webcam frames over a WebSocket.

Run:  python -m uvicorn app.server:app --port 8000   (then open http://localhost:8000)

Protocol on ``/ws``:
  client -> server  binary   one JPEG-encoded frame
  client -> server  text     {"type": "calibrate"} | {"type": "reset"} |
                             {"type": "config", "values": {...}}
  server -> client  text     JSON analysis result for each frame (see DriverMonitor.process)
"""
from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from driver_monitor import DriverMonitor, MonitorConfig, __version__
from driver_monitor.eye_cnn import DEFAULT_MODEL

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="Driver Monitoring System", version=__version__)
_executor = ThreadPoolExecutor(max_workers=4)


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    meta_path = DEFAULT_MODEL.with_suffix(".json")
    cnn = {"available": DEFAULT_MODEL.exists()}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        cnn["test_metrics"] = meta.get("test_metrics")
        cnn["dataset"] = meta.get("dataset")
    return {"status": "ok", "version": __version__, "cnn": cnn}


@app.get("/api/config")
def default_config():
    return JSONResponse(MonitorConfig().to_dict())


@app.websocket("/ws")
async def analyse(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()
    monitor = await loop.run_in_executor(_executor, DriverMonitor)
    try:
        await ws.send_text(json.dumps({"type": "hello", "config": monitor.config.to_dict(),
                                       "cnn_available": monitor.cnn.available}))
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                cmd = json.loads(msg["text"])
                if cmd.get("type") == "calibrate":
                    monitor.start_calibration()
                elif cmd.get("type") == "reset":
                    monitor.reset()
                elif cmd.get("type") == "config":
                    monitor.config.update(cmd.get("values", {}))
                await ws.send_text(json.dumps({"type": "ack", "config": monitor.config.to_dict()}))
                continue
            data = msg.get("bytes")
            if not data:
                continue
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            t0 = time.perf_counter()
            result = await loop.run_in_executor(_executor, monitor.process, frame)
            result["type"] = "result"
            result["processing_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            await ws.send_text(json.dumps(result))
    except WebSocketDisconnect:
        pass
    finally:
        monitor.close()


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
