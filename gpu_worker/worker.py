"""GPU training worker for the Synthetic Renewables dashboard.

Runs on the GPU server and is reached by the dashboard over Tailscale. The dashboard sends the prepared training arrays; this
service trains the model on the GPU (mlmodels.py) and hands the weights back. One job at a time, the rest waits in a queue.

    pip install fastapi "uvicorn[standard]" numpy torch
    export SYNTH_GPU_TOKEN=<long random secret>          # the dashboard uses the same value as SYNTH_RE_GPU_TOKEN
    uvicorn worker:app --host <tailscale-ip> --port 9000
"""
from __future__ import annotations

import io
import json
import logging
import os
import queue
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "fastapi_app"))        # also works from a checkout of the whole project
import mlmodels  # noqa: E402

log = logging.getLogger("gpu_worker")
logging.basicConfig(level=logging.INFO)
TOKEN = os.environ.get("SYNTH_GPU_TOKEN", "")
WORKDIR = Path(os.environ.get("SYNTH_GPU_WORKDIR") or tempfile.gettempdir()) / "gpu_worker_jobs"
WORKDIR.mkdir(parents=True, exist_ok=True)
KEEP_SECONDS = 3600

app = FastAPI(title="Synthetic Renewables GPU worker")
jobs: Dict[str, Dict[str, Any]] = {}
q: "queue.Queue[str]" = queue.Queue()


def auth(authorization: str = Header(default="")) -> None:
    if TOKEN and authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "Bad token")


def _find_device() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "no torch"


DEVICE = _find_device()          # looked up once at start (CUDA needs a few seconds for its first call), so /health answers at once
log.info("device: %s", DEVICE)


def device_name() -> str:
    return DEVICE


def _worker() -> None:
    while True:
        jid = q.get()
        job = jobs.get(jid)
        if not job:
            continue
        job.update(status="running", message="Starting")
        log.info("job %s started: %s on %s", jid, job["params"]["arch"], device_name())
        try:
            d = np.load(job["dir"] / "data.npz")
            Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
            p = job["params"]
            init = mlmodels.TorchModel.load(job["dir"] / "init.pt") if (job["dir"] / "init.pt").exists() else None

            def progress(frac: float, msg: str = "") -> None:
                job.update(progress=float(frac), message=msg)

            model, hist = mlmodels.train(p["arch"], Xtr, ytr, Xva, yva, p["hp"], progress=progress, init=init,
                                         freeze=p.get("freeze", False), restore_best=p.get("restore_best", True))
            model.save(job["dir"] / "model.pt")
            job.update(status="done", progress=1.0, message="Done", history=hist, device=device_name())
            log.info("job %s done", jid)
        except Exception as exc:  # noqa: BLE001
            log.exception("job %s failed", jid)
            job.update(status="error", error=str(exc) or exc.__class__.__name__, message="Failed")
        finally:
            job["finished"] = time.time()
            for f in ("data.npz", "init.pt"):
                (job["dir"] / f).unlink(missing_ok=True)


threading.Thread(target=_worker, daemon=True).start()


def _cleanup() -> None:
    now = time.time()
    for jid in [k for k, j in jobs.items() if j.get("finished") and now - j["finished"] > KEEP_SECONDS]:
        _drop(jid)


def _drop(jid: str) -> None:
    j = jobs.pop(jid, None)
    if j:
        for f in j["dir"].glob("*"):
            f.unlink(missing_ok=True)
        j["dir"].rmdir()


@app.get("/health")
def health(_: None = Depends(auth)):
    return {"ok": True, "device": device_name(), "queued": q.qsize(), "torch": mlmodels.torch_available()}


@app.post("/jobs")
def create(params: Dict[str, Any], _: None = Depends(auth)):
    """Step 1: register a job. The data follows as raw bodies (PUT .../data, optional PUT .../init), then POST .../start."""
    _cleanup()
    if params.get("arch") not in mlmodels.ARCH_INFO or params["arch"] == "linear":
        raise HTTPException(400, "Unsupported architecture")
    jid = uuid.uuid4().hex[:12]
    d = WORKDIR / jid
    d.mkdir(parents=True)
    jobs[jid] = {"id": jid, "dir": d, "params": params, "status": "uploading", "progress": 0.0, "message": "Receiving data", "error": None}
    return {"id": jid}


def _size(j: Dict[str, Any], name: str) -> int:
    f = j["dir"] / name
    return f.stat().st_size if f.exists() else 0


async def _save(request: Request, jid: str, name: str, offset: int) -> Dict[str, Any]:
    """Receive one piece of a file at `offset` (pieces are small and can be repeated, so a dropped connection costs little)."""
    j = jobs.get(jid)
    if not j or j["status"] != "uploading":
        raise HTTPException(404, "Unknown job")
    if offset > _size(j, name):
        raise HTTPException(409, "Gap in upload")
    f = j["dir"] / name
    with open(f, "r+b" if f.exists() else "wb") as out:
        out.seek(offset)
        async for chunk in request.stream():                 # raw body, no multipart parsing
            out.write(chunk)
    return {"size": _size(j, name)}


@app.put("/jobs/{jid}/data")
async def put_data(jid: str, request: Request, offset: int = 0, _: None = Depends(auth)):
    return await _save(request, jid, "data.npz", offset)


@app.put("/jobs/{jid}/init")
async def put_init(jid: str, request: Request, offset: int = 0, _: None = Depends(auth)):
    return await _save(request, jid, "init.pt", offset)


@app.get("/jobs/{jid}/size/{name}")
def size(jid: str, name: str, _: None = Depends(auth)):
    j = jobs.get(jid)
    if not j or name not in ("data", "init"):
        raise HTTPException(404, "Unknown job")
    return {"size": _size(j, "data.npz" if name == "data" else "init.pt")}


@app.post("/jobs/{jid}/start")
def start(jid: str, data_size: int, init_size: int = 0, _: None = Depends(auth)):
    j = jobs.get(jid)
    if not j or _size(j, "data.npz") != data_size or _size(j, "init.pt") != init_size:
        raise HTTPException(409, "Upload incomplete")
    if j["status"] == "uploading":
        j.update(status="queued", message="Queued")
        q.put(jid)
    return {"ok": True}


@app.get("/jobs/{jid}")
def job(jid: str, _: None = Depends(auth)):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Unknown job")
    return {k: v for k, v in j.items() if k not in ("dir", "params")}


@app.get("/jobs/{jid}/weights")
def weights(jid: str, _: None = Depends(auth)):
    j = jobs.get(jid)
    if not j or j["status"] != "done":
        raise HTTPException(404, "No weights")
    return FileResponse(j["dir"] / "model.pt", media_type="application/octet-stream")


@app.delete("/jobs/{jid}")
def delete(jid: str, _: None = Depends(auth)):
    j = jobs.get(jid)
    if j and j["status"] in ("done", "error"):
        _drop(jid)
    return {"ok": True}
