"""ICON-D2 (Zarr archive) and ECMWF (PostgreSQL) forecasts as weather sources of the Pre-train tab.

They take over the ids `srv_icon_d2` and `srv_ecmwf` of the old Parquet readers (servernwp.py), so models trained earlier
keep their source names. Active when the ICON-D2 Zarr folder exists (settings.ICON_D2_DIR) or the weather database is set
(SYNTH_RE_ERA5_DB_URL); then they are the only forecast sources offered.

For a run's location the nearest points are blended by inverse distance, as before. For every hour the latest forecast
whose lead time lies in the chosen window is used. ICON-D2 has one run a day (09 UTC), so a window of 24 hours or more is
needed to cover every hour; ECMWF has two (00 and 12 UTC).
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import mlprep, parkdata, servernwp, settings, weather

MAX_KM = float(os.environ.get("SYNTH_RE_NWP_MAX_KM", "50"))      # farther than this from the nearest point -> error
N_POINTS = 3                                                     # nearest points that are blended
DEFAULT_LEAD = parkdata.DEFAULT_LEAD

# id -> (label, description, lead-time limit in hours)
SOURCE_INFO = {
    "srv_icon_d2": ("ICON-D2", "DWD high-resolution model (2.2 km): one forecast run a day at 09 UTC. "
                    "Use a lead-time window of at least 24 hours.", 48),
    "srv_ecmwf": ("ECMWF IFS", "ECMWF global model: forecast runs at 00 and 12 UTC.", 57),
}
RADIATION = ["shortwave_radiation", "direct_radiation", "diffuse_radiation"]
FEATURES = {
    # ICON-D2: surface values here; the real model layers come as `extra_features` (see layer_features)
    "srv_icon_d2": ["wind_speed_10m", "u_wind_10m", "v_wind_10m", "wind_gust_10m", "temp_2m", "dew_point_2m",
                    "relative_humidity_2m", "cloud_cover"] + RADIATION,
    "srv_ecmwf": ["wind_speed_100m", "u_wind_100m", "v_wind_100m", "wind_speed_10m", "u_wind_10m", "v_wind_10m",
                  "wind_speed_200m", "u_wind_200m", "v_wind_200m", "temp_2m", "dew_point_2m", "pressure"] + RADIATION,
}
LEGACY_ML = {"wind_speed_100m", "u_wind_100m", "v_wind_100m", "wind_speed_200m", "u_wind_200m", "v_wind_200m", "pressure"}
LAYER_LABEL = {"wind_speed": "Wind speed", "u": "Wind u component", "v": "Wind v component", "t": "Temperature", "p": "Pressure",
               "qv": "Specific humidity"}
LAYER_UNIT = {"wind_speed": "m/s", "u": "m/s", "v": "m/s", "t": "K", "p": "Pa", "qv": "kg/kg"}
_ICON_ML = {"store": "icon_d2_ml.zarr", "lead_unit_h": 1.0}          # model levels: u, v, p (height in m per level)
_ICON_SL = {"u_10m": "u_wind_10m", "v_10m": "v_wind_10m", "vmax_10m": "wind_gust_10m", "t_2m": "temp_2m", "td_2m": "dew_point_2m",
            "relhum_2m": "relative_humidity_2m", "clct": "cloud_cover"}


def is_source(source: str) -> bool:
    return source in SOURCE_INFO


def active() -> bool:
    """True when the Zarr archive or the weather database is there, so these readers replace the Parquet ones."""
    return (weather._zdir() / "icon_d2_sl.zarr").exists() or bool(settings.ERA5_DB_URL)


def _spec(source: str) -> dict:
    return weather._BY_ID["icon_d2_sl" if source == "srv_icon_d2" else "ecmwf_wind"]


def _points(source: str) -> pd.DataFrame:
    return weather._points(_spec(source))


def _check(source: str) -> None:
    """Raise a readable error when the data behind a source cannot be reached."""
    if source == "srv_icon_d2":
        weather._zstore(_spec(source))
    elif not settings.ERA5_DB_URL:
        raise ValueError("Weather data is not available on this server.")


def layer_features() -> List[dict]:
    """Every real model layer of the ICON-D2 multi-level store with its inputs, lowest layer first. Heights are approximate."""
    spec = weather._BY_ID["icon_d2_ml"]
    levels = weather._info(spec)["levels"]
    out = []
    for lv in levels:
        for var in ("wind_speed", "u", "v", "t", "p", "qv"):
            out.append({"id": f"{var}_L{lv['level']}", "label": f"{LAYER_LABEL[var]} · layer {lv['level']} (≈ {lv['height']} m)",
                        "hint": f"{LAYER_UNIT[var]} · model layer, height above ground approximate", "height": lv["height"]})
    return out


def sources() -> List[dict]:
    out = []
    for sid, (label, desc, lead_max) in SOURCE_INFO.items():
        n, reason, start, end, extra = 0, None, None, None, []
        try:
            _check(sid)
            n = int(len(_points(sid)))
            info = weather._info(_spec(sid))
            start, end, lead_max = info["start"], info["end"], int(info.get("lead_max", lead_max))
            if not n:
                reason = "No data found."
            if sid == "srv_icon_d2":
                try:
                    extra = layer_features()
                except Exception:  # noqa: BLE001 - no multi-level store: surface inputs only
                    extra = []
        except Exception as exc:  # noqa: BLE001 - the form shows why a source is not usable
            reason = str(exc) if isinstance(exc, ValueError) else "Data not reachable."
        out.append({"id": sid, "label": label, "description": desc, "available": n > 0, "points": n, "start": start, "end": end,
                    "package": True, "server": True, "features": FEATURES[sid], "extra_features": extra, "reason": reason,
                    "lead": {"min": 0, "max": lead_max, "default": list(DEFAULT_LEAD)}})
    return out


def nearest(source: str, lat: float, lon: float, k: int = N_POINTS) -> List[Tuple[int, float]]:
    """The k points nearest to (lat, lon) as (point id, distance in km)."""
    pts = _points(source)
    if pts.empty:
        raise ValueError(f"No {SOURCE_INFO[source][0]} points found.")
    d = np.asarray(weather.core._haversine_km(lat, lon, pts["lat"].values, pts["lon"].values), dtype=float)
    order = np.argsort(d)[:k]
    return [(int(pts["pid"].iloc[i]), float(d[i])) for i in order]


# ------------------------------------------------------------------ frames
def _to_frame(init: pd.DatetimeIndex, leads: np.ndarray, cols: Dict[str, np.ndarray], j: int) -> pd.DataFrame:
    """Columns of shape (runs, leads, points) -> rows of point j: starttime, lead, valid and one column per feature."""
    ni, nl = len(init), len(leads)
    out = pd.DataFrame({"starttime": np.repeat(init.values, nl), "lead": np.tile(leads, ni)})
    for name, a in cols.items():
        out[name] = a[:, :, j].reshape(-1)
    out["starttime"] = pd.to_datetime(out["starttime"], utc=True)
    return out


def _at_height(a: np.ndarray, z: np.ndarray, h: float) -> np.ndarray:
    """Linear interpolation in height. a: (runs, leads, levels, points), z: (levels, points) ascending; clamped at the ends."""
    out = np.empty(a.shape[:2] + (a.shape[3],))
    for j in range(a.shape[3]):
        zj = z[:, j]
        if h <= zj[0]:
            out[..., j] = a[:, :, 0, j]
        elif h >= zj[-1]:
            out[..., j] = a[:, :, -1, j]
        else:
            k = int(np.searchsorted(zj, h))
            f = (h - zj[k - 1]) / (zj[k] - zj[k - 1])
            out[..., j] = (1 - f) * a[:, :, k - 1, j] + f * a[:, :, k, j]
    return out


def _icon_levels(gm, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lowest model levels (up to just above 250 m) as (level indices, heights above ground of shape (levels, points))."""
    nlev = int(gm["u"].shape[2])
    h = np.asarray(gm["height"][:], dtype="float64")
    if h.ndim == 1 and h.shape[0] == nlev:
        hh = np.tile(h[:, None], (1, len(pts)))
    elif h.ndim == 2 and h.shape[0] == nlev:
        hh = h[:, pts]
    elif h.ndim == 2 and h.shape[1] == nlev:
        hh = h[pts, :].T
    else:
        raise ValueError("ICON-D2 data has an unexpected layout (height).")
    order = np.argsort(hh.mean(axis=1))
    mean = hh.mean(axis=1)[order]
    k = int(np.searchsorted(mean, 250.0)) + 1
    lev = order[:max(2, min(k, nlev))]
    z = hh[lev]
    if z[0].max() >= 40.0:                                  # heights above sea level: the lowest full level is about 10 m above ground
        z = z - z[0][None, :] + 10.0
    return lev, z


def _icon_ml_frames(pos: List[int], lead_from: int, lead_to: int, want=None) -> List[pd.DataFrame]:
    """Inputs from the model-level store. Real layers (`u_L60`, ...) as requested in `want`; winds at 100 and 200 m (interpolated
    in height) and pressure at the lowest level only for models trained earlier that ask for them (or when `want` is None)."""
    wanted = set(want) if want is not None else set(LEGACY_ML)
    if not (wanted & LEGACY_ML) and not any(mlprep.LAYER_RE.match(w) for w in wanted):
        return [pd.DataFrame() for _ in pos]                   # nothing from the multi-level store is needed: do not open it
    gm = weather._zstore(_ICON_ML)
    init, lead = weather._z_init(gm), weather._z_lead(_ICON_ML, gm)
    lm = np.where((lead >= lead_from - 1e-9) & (lead <= lead_to + 1e-9))[0]
    if not len(lm):
        return [pd.DataFrame() for _ in pos]
    pts = np.asarray(pos, dtype="int64")
    ii, ll = slice(0, len(init)), slice(int(lm[0]), int(lm[-1]) + 1)
    cols: Dict[str, np.ndarray] = {}
    layered = sorted({(m.group(1), int(m.group(2))) for w in wanted for m in [mlprep.LAYER_RE.match(w)] if m})
    if layered:
        ids_all = np.asarray(gm["level"][:])
        pos_of = {int(v): i for i, v in enumerate(ids_all)}
        levels = sorted({lvl for _, lvl in layered})
        missing = [lvl for lvl in levels if lvl not in pos_of]
        if missing:
            raise ValueError(f"ICON-D2 has no model layer {missing[0]}.")
        lev_idx = np.array([pos_of[lvl] for lvl in levels], dtype="int64")
        need = sorted({"u" if v == "wind_speed" else v for v, _ in layered} | ({"v"} if any(v == "wind_speed" for v, _ in layered) else set()))
        decoded = {v: weather._z_decode(gm, v, ii, ll, pts, lev_idx) for v in need}
        for k, lvl in enumerate(levels):
            for v in need:                                   # wind speed is computed after the points are blended (from u and v)
                cols[f"{v}_L{lvl}"] = decoded[v][:, :, k, :]
    if wanted & LEGACY_ML:
        lev, z = _icon_levels(gm, pts)
        u = weather._z_decode(gm, "u", ii, ll, pts, lev)
        v = weather._z_decode(gm, "v", ii, ll, pts, lev)
        p = weather._z_decode(gm, "p", ii, ll, pts, lev)
        cols.update({"u_wind_100m": _at_height(u, z, 100.0), "v_wind_100m": _at_height(v, z, 100.0),
                     "u_wind_200m": _at_height(u, z, 200.0), "v_wind_200m": _at_height(v, z, 200.0), "pressure": p[:, :, 0, :]})
    if not cols:
        return [pd.DataFrame() for _ in pos]
    return [_to_frame(init, lead[lm], cols, j) for j in range(len(pos))]


def _icon_frames(pos: List[int], lead_from: int, lead_to: int, want=None) -> List[pd.DataFrame]:
    sl = _icon_sl_rad_frames(pos, lead_from, lead_to)
    try:
        ml = _icon_ml_frames(pos, lead_from, lead_to, want)
    except ValueError as exc:
        if "not available" in str(exc):                     # no model-level store: weather without 100/200 m wind and pressure
            return sl
        raise
    except KeyError as exc:
        raise ValueError(f"ICON-D2 data has an unexpected layout (missing {exc}).")
    if want is not None and not any(len(m) for m in ml):                # nothing from the multi-level store was asked for
        return sl
    return [f.merge(m, on=["starttime", "lead"], how="inner") if len(f) and len(m) else pd.DataFrame() for f, m in zip(sl, ml)]


def _icon_sl_rad_frames(pos: List[int], lead_from: int, lead_to: int) -> List[pd.DataFrame]:
    sl_spec, rad_spec = weather._BY_ID["icon_d2_sl"], weather._BY_ID["icon_d2_rad"]
    g = weather._zstore(sl_spec)
    init, lead = weather._z_init(g), weather._z_lead(sl_spec, g)
    lm = np.where((lead >= lead_from - 1e-9) & (lead <= lead_to + 1e-9))[0]
    if not len(lm):
        return [pd.DataFrame() for _ in pos]
    pts = np.asarray(pos, dtype="int64")
    ii, ll = slice(0, len(init)), slice(int(lm[0]), int(lm[-1]) + 1)
    cols = {new: weather._z_decode(g, old, ii, ll, pts) for old, new in _ICON_SL.items()}
    cols["relative_humidity_2m"] = np.clip(cols["relative_humidity_2m"], 0, 100)
    sl = [_to_frame(init, lead[lm], cols, j) for j in range(len(pos))]

    # Radiation: the store keeps the mean since the start of the run; the mean over the hour before each valid time is
    # (A(h) * h - A(h-1) * (h-1)) with A in W/m2 and h in hours. Lead 0 has no previous hour.
    try:
        gr = weather._zstore(rad_spec)
    except ValueError:                                                          # no radiation store: weather without radiation
        return sl
    rinit, rlead = weather._z_init(gr), weather._z_lead(rad_spec, gr)
    hours = np.where((np.abs(rlead - np.round(rlead)) < 1e-6) & (rlead >= max(lead_from - 1, 0) - 1e-9) & (rlead <= lead_to + 1e-9))[0]
    if not len(hours):
        return sl
    rl = slice(int(hours[0]), int(hours[-1]) + 1)
    step = max(1, int(round(1.0 / rad_spec["step_h"])))                      # array steps per hour (4 for 15 minutes)
    hidx = np.arange(rl.start, rl.stop, step)
    hl = rlead[hidx]
    direct = weather._z_decode(gr, "aswdir_s", slice(0, len(rinit)), rl, pts)[:, ::step]
    diffuse = weather._z_decode(gr, "aswdifd_s", slice(0, len(rinit)), rl, pts)[:, ::step]

    def hourly(a: np.ndarray) -> np.ndarray:
        e = a * hl[None, :, None]
        out = np.full_like(a, np.nan)
        out[:, 1:] = np.clip(np.diff(e, axis=1), 0, None)
        return out

    hd, hf = hourly(direct), hourly(diffuse)
    keep = hl >= lead_from - 1e-9
    rad_cols = {"direct_radiation": hd[:, keep], "diffuse_radiation": hf[:, keep], "shortwave_radiation": (hd + hf)[:, keep]}
    out = []
    for j, f in enumerate(sl):
        r = _to_frame(rinit, hl[keep], rad_cols, j).dropna(subset=["shortwave_radiation"])
        out.append(f.merge(r, on=["starttime", "lead"], how="inner") if len(r) else pd.DataFrame())
    return out


def _irr_scale(a: pd.Series) -> float:
    """Irradiance in the ECMWF tables is either W/m2 or J/m2 per hour; energy values are in the millions."""
    v = a.dropna()
    return 1.0 / 3600.0 if len(v) and float(v.quantile(0.99)) > 3000.0 else 1.0


def _ecmwf_frames(ids: List[int], lead_from: int, lead_to: int) -> List[pd.DataFrame]:
    wind = pd.DataFrame(weather._rows(
        "SELECT grid_id, starttime, forecasttime, u_wind_10m, v_wind_10m, u_wind_100m, v_wind_100m, u_wind_200m, v_wind_200m, "
        "temp_2m, dew_point_2m FROM ecmwf_wind_sl WHERE grid_id = ANY(%s) AND forecasttime BETWEEN %s AND %s",
        (ids, lead_from, lead_to)), columns=["grid_id", "starttime", "lead", "u_wind_10m", "v_wind_10m", "u_wind_100m", "v_wind_100m",
                                              "u_wind_200m", "v_wind_200m", "temp_2m", "dew_point_2m"])
    sol = pd.DataFrame(weather._rows(
        "SELECT grid_id, starttime, forecasttime, ssrd, fdir, sp FROM ecmwf_solar "
        "WHERE grid_id = ANY(%s) AND forecasttime BETWEEN %s AND %s", (ids, lead_from, lead_to)),
        columns=["grid_id", "starttime", "lead", "ssrd", "fdir", "pressure"])
    out = []
    for gid in ids:
        w = wind[wind["grid_id"] == gid].drop(columns="grid_id").copy()
        if w.empty:
            out.append(pd.DataFrame())
            continue
        w["starttime"] = pd.to_datetime(w["starttime"], utc=True)
        w["lead"] = w["lead"].astype(float)
        s = sol[sol["grid_id"] == gid].dropna(subset=["ssrd", "fdir"]).copy()      # lead 0 has no radiation
        if len(s):
            k = _irr_scale(s["ssrd"])
            total = (s["ssrd"].astype(float) * k).clip(lower=0)
            direct = (s["fdir"].astype(float) * k).clip(lower=0).clip(upper=total)
            r = pd.DataFrame({"starttime": pd.to_datetime(s["starttime"], utc=True).to_numpy(), "lead": s["lead"].astype(float).to_numpy(),
                              "shortwave_radiation": total.to_numpy(), "direct_radiation": direct.to_numpy(),
                              "diffuse_radiation": (total - direct).to_numpy(), "pressure": s["pressure"].astype(float).to_numpy()})
            r["starttime"] = pd.to_datetime(r["starttime"], utc=True)
            w = w.merge(r, on=["starttime", "lead"], how="inner")
        out.append(w)
    return out


def _finish(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["valid"] = f["starttime"] + pd.to_timedelta(f["lead"], unit="h")
    return parkdata.pick_latest(f)


@lru_cache(maxsize=8)
def _load(source: str, lat: float, lon: float, lead_from: int, lead_to: int, want=None) -> Tuple[pd.DataFrame, dict]:
    _check(source)
    near = nearest(source, lat, lon)
    if near[0][1] > MAX_KM:
        raise ValueError(f"The nearest {SOURCE_INFO[source][0]} point is {near[0][1]:.0f} km from the park "
                         f"(limit {MAX_KM:.0f} km). Choose another weather model.")
    w = servernwp.weights_of([d for _, d in near])
    ids = [i for i, _ in near]
    frames = _icon_frames(ids, lead_from, lead_to, want) if source == "srv_icon_d2" else _ecmwf_frames(ids, lead_from, lead_to)
    series, weights = {}, {}
    for pid, f, wi in zip(ids, frames, w):
        if wi > 0 and len(f):
            series[str(pid)] = _finish(f)
            weights[str(pid)] = wi
    if not series:
        raise ValueError(f"No forecasts with a lead time of {lead_from} to {lead_to} h at this location.")
    wx = parkdata.combine_points(series, weights)
    if "u_wind_200m" in wx.columns:
        wx["wind_speed_200m"] = np.hypot(wx["u_wind_200m"], wx["v_wind_200m"])
    for c in [c for c in wx.columns if c.startswith("u_L")]:               # wind speed of a real layer from its blended components
        if "v_" + c[2:] in wx.columns:
            wx["wind_speed_" + c[2:]] = np.hypot(wx[c], wx["v_" + c[2:]])
    if wx.empty:
        raise ValueError("The points share no forecast hours in this lead-time window. Try a wider window.")
    note = {"source": source, "grid_points": len(series), "distance_km": round(near[0][1], 1), "lead_from": lead_from,
            "lead_to": lead_to, "start": str(wx.index.min()), "end": str(wx.index.max())}
    return wx, note


def load_weather(source: str, lat: float, lon: float, lead_from: int, lead_to: int, want=None) -> Tuple[pd.DataFrame, dict]:
    """Hourly weather at (lat, lon) from the forecasts with a lead time in [lead_from, lead_to] hours. `want` lists the columns
    that are needed (model layers are only read when asked for); None = the columns offered before layers existed."""
    if source not in SOURCE_INFO:
        raise ValueError(f"Unknown weather source '{source}'")
    if lead_from > lead_to:
        raise ValueError("The lead-time window must start before it ends.")
    return _load(source, round(float(lat), 4), round(float(lon), 4), int(lead_from), int(lead_to),
                 tuple(sorted(set(want))) if want is not None else None)
