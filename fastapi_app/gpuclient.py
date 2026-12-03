"""Neural-network training on a remote GPU server (see gpu_worker/). The dashboard prepares the training arrays as always and
sends them to the worker; the worker trains on its GPU and returns the weights. If the GPU server does not answer, training runs
on this server instead. Linear regression always runs here (it takes seconds)."""
from __future__ import annotations

import io
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import mlmodels, settings

log = logging.getLogger("synth_re.gpu")
ProgressFn = mlmodels.ProgressFn


class GpuError(RuntimeError):
    """The GPU server accepted the job but training failed there."""


def enabled() -> bool:
    return bool(settings.GPU_URL)


def _headers() -> Dict[str, str]:
    return {"Authorization": f"Bearer {settings.GPU_TOKEN}"} if settings.GPU_TOKEN else {}


def status() -> Dict[str, object]:
    """Is the GPU server configured and reachable? (short timeout, never raises)"""
    if not enabled():
        return {"configured": False, "online": False}
    import requests
    try:
        r = requests.get(f"{settings.GPU_URL}/health", headers=_headers(), timeout=6)
        r.raise_for_status()
        return {"configured": True, "online": True, **r.json()}
    except Exception as exc:  # noqa: BLE001
        code = getattr(getattr(exc, "response", None), "status_code", None)
        why = "wrong token" if code in (401, 403) else f"HTTP {code}" if code else "no answer" if "Timeout" in type(exc).__name__ else "connection failed"
        return {"configured": True, "online": False, "error": str(exc)[:200], "why": why}


def _retry(fn, tries: int = 4, wait: float = 3.0):
    """Run a request; short network hiccups (timeouts, dropped connections) are retried."""
    import requests
    for i in range(tries):
        try:
            return fn()
        except (requests.ConnectionError, requests.Timeout) as exc:
            if i == tries - 1:
                raise
            log.warning("GPU request failed (%s), retrying", exc)
            time.sleep(wait * (i + 1))


CHUNK = 8 * 1024 * 1024


def _upload(url: str, hd: dict, ct: dict, job: str, name: str, payload, progress: ProgressFn) -> None:
    """Send a file in pieces of 8 MB. If a piece fails, ask the worker how much it has and carry on from there."""
    import requests
    total, sent, failures = len(payload), 0, 0
    while sent < total:
        piece = bytes(payload[sent:sent + CHUNK])
        try:
            r = requests.put(f"{url}/jobs/{job}/{name}", headers=ct, params={"offset": sent}, data=piece, timeout=(5, 120))
            r.raise_for_status()
            sent += len(piece)
            failures = 0
        except requests.RequestException as exc:
            failures += 1
            if failures > 8:
                raise
            log.warning("GPU upload piece failed (%s), resuming", exc)
            time.sleep(min(2.0 * failures, 10.0))
            try:
                sent = min(total, int(requests.get(f"{url}/jobs/{job}/size/{name}", headers=hd, timeout=15).json()["size"]))
            except requests.RequestException:
                pass
        if progress and name == "data":
            progress(0.0, f"Sending data to the GPU server · {100 * sent // max(total, 1)}% of {total / 1e6:.0f} MB")


def _remote_train(arch: str, Xtr, ytr, Xva, yva, hp: dict, progress: ProgressFn, init, freeze: bool,
                  restore_best: bool) -> Tuple[object, dict]:
    import requests
    url, hd = settings.GPU_URL, _headers()
    buf = io.BytesIO()
    if progress:
        progress(0.0, "Packing data for the GPU server")
    np.savez_compressed(buf, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)       # overlapping windows compress well
    data = buf.getbuffer()
    init_bytes = None
    if init is not None:
        with tempfile.TemporaryDirectory() as d:
            init.save(Path(d) / "init.pt")
            init_bytes = (Path(d) / "init.pt").read_bytes()
    params = {"arch": arch, "hp": hp, "freeze": bool(freeze), "restore_best": bool(restore_best)}
    ct = {**hd, "Content-Type": "application/octet-stream"}
    job = _retry(lambda: requests.post(f"{url}/jobs", headers=hd, json=params, timeout=(5, 60)))
    job.raise_for_status()
    job = job.json()["id"]
    try:
        _upload(url, hd, ct, job, "data", data, progress)
        if init_bytes is not None:
            _upload(url, hd, ct, job, "init", init_bytes, progress)
        _retry(lambda: requests.post(f"{url}/jobs/{job}/start", headers=hd, timeout=(5, 60),
                                     params={"data_size": len(data), "init_size": len(init_bytes or b"")}).raise_for_status())
        failures = 0
        while True:
            time.sleep(1.0)
            try:
                st = requests.get(f"{url}/jobs/{job}", headers=hd, timeout=20).json()
                failures = 0
            except (requests.ConnectionError, requests.Timeout) as exc:    # the worker may be busy for a moment: keep waiting
                failures += 1
                if failures > 30:
                    raise
                log.warning("GPU status request failed (%s)", exc)
                continue
            if progress:
                progress(float(st.get("progress") or 0.0), f"GPU · {st.get('message') or ''}")
            if st["status"] == "error":
                raise GpuError(st.get("error") or "Training failed on the GPU server")
            if st["status"] == "done":
                break
        w = _retry(lambda: requests.get(f"{url}/jobs/{job}/weights", headers=hd, timeout=(5, 300)))
        w.raise_for_status()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            path.write_bytes(w.content)
            model = mlmodels.TorchModel.load(path)
        hist = st["history"]
        hist["device"] = st.get("device") or "gpu"
        return model, hist
    finally:
        try:
            requests.delete(f"{url}/jobs/{job}", headers=hd, timeout=5)
        except Exception:  # noqa: BLE001
            pass


def train(arch: str, Xtr, ytr, Xva, yva, hp: dict, progress: ProgressFn = None, init=None, freeze: bool = False,
          restore_best: bool = True) -> Tuple[object, Dict[str, List[float]]]:
    """Same as mlmodels.train, on the GPU server when configured and reachable."""
    if arch != "linear" and enabled():
        st = status()
        if st.get("online"):
            log.info("training %s on the GPU server", arch)
            return _remote_train(arch, Xtr, ytr, Xva, yva, hp, progress, init, freeze, restore_best)
        log.warning("GPU server %s not usable (%s); training %s on this server", settings.GPU_URL, st.get("error"), arch)
        if progress:
            progress(0.0, f"GPU server not reachable ({st.get('why', 'unknown')}), training on this server")
    return mlmodels.train(arch, Xtr, ytr, Xva, yva, hp, progress=progress, init=init, freeze=freeze, restore_best=restore_best)
