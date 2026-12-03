"""Weather tab: download weather data of the server archive (ERA5 and CAMS from PostgreSQL) as CSV or Parquet.

A request names a dataset, an area (the nearest point, a bounding box or all points), a period and the variables. It is
validated and sized first (`estimate`), then prepared in a background job (`run_download`) that reads the database in
batches of points and writes the file into the user's own storage folder (`<user>/downloads/<id>.<csv|parquet>`).
Only identifiers of the catalogue below ever reach the SQL text; all values are query parameters.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import core, jobs, settings, storage

DECOYS = int(os.environ.get("SYNTH_RE_WEATHER_DECOYS", "10"))               # real parks added to a masked request
MAX_ROWS = int(os.environ.get("SYNTH_RE_WEATHER_MAX_ROWS", "30000000"))     # rows of one request
KEEP = int(os.environ.get("SYNTH_RE_WEATHER_KEEP", "20"))                   # prepared files kept per user
BATCH_ROWS = 400_000                                                         # rows read from the database at once
FORMATS = ("csv", "parquet")
_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_lock = threading.RLock()


def _v(label: str, unit: str, expr: str) -> dict:
    return {"label": label, "unit": unit, "expr": expr}


def _z(label: str, unit: str, op: str, *names: str) -> dict:
    """A variable read from a Zarr archive: raw field, wind speed from u and v, or a mean over each step."""
    return {"label": label, "unit": unit, "op": op, "names": list(names)}


# --------------------------------------------------------------------------------------------- catalogue
DATASETS: List[dict] = [
    {"id": "icon_d2", "name": "ICON-D2", "type": "Forecast", "icon": "forecast", "zarr": True, "mask": True, "forecast": True,
     "single_only": True, "parts": ["icon_d2_sl", "icon_d2_rad"], "store": "icon_d2_sl.zarr", "step_h": 0.25, "lead_unit_h": 1.0,
     "summary": "German weather service model, 2.2 km grid, one run a day at 09 UTC. Surface fields hourly, radiation every 15 minutes.",
     "note": "Times are UTC. Surface data is hourly, radiation every 15 minutes. The nearest point can be a few km away. run_time + lead_hours = the hour a row is valid for.",
     "vars": {}, "default_vars": ["wind_speed_10m", "t_2m"]},
    {"id": "icon_d2_ml", "name": "ICON-D2 multi level", "type": "Forecast", "icon": "forecast", "zarr": True, "forecast": True,
     "layered": True, "store": "icon_d2_ml.zarr", "step_h": 1.0, "lead_unit_h": 1.0,
     "summary": "German weather service model, 2.2 km grid, one run a day at 09 UTC. Wind, temperature, pressure and humidity on several levels, hourly.",
     "note": "Times are UTC. Each input is written per chosen layer (e.g. u_L58). Heights are approximate, above ground. Units: m/s, K, Pa, kg/kg. The nearest point can be a few km away. run_time + lead_hours = the hour a row is valid for.",
     "vars": {
         "wind_speed": _z("Wind speed", "m/s", "wind_speed", "u", "v"),
         "u": _z("Wind u component", "m/s", "raw", "u"),
         "v": _z("Wind v component", "m/s", "raw", "v"),
         "t": _z("Temperature", "K", "raw", "t"),
         "p": _z("Pressure", "Pa", "raw", "p"),
         "qv": _z("Specific humidity", "kg/kg", "raw", "qv"),
     },
     "default_vars": ["wind_speed", "t"]},
    {"id": "icon_d2_sl", "hidden": True, "name": "ICON-D2 surface", "type": "Forecast", "icon": "forecast",
     "summary": "German weather service model, 2.2 km grid, one run a day at 09 UTC.",
     "zarr": True, "mask": True, "store": "icon_d2_sl.zarr", "forecast": True, "step_h": 1.0, "lead_unit_h": 1.0,
     "note": "Times are UTC. The nearest point can be a few km away. run_time + lead_hours = the hour a row is valid for.",
     "vars": {
         "wind_speed_10m": _z("Wind speed 10 m", "m/s", "wind_speed", "u_10m", "v_10m"),
         "u_10m": _z("Wind u component 10 m", "m/s", "raw", "u_10m"),
         "v_10m": _z("Wind v component 10 m", "m/s", "raw", "v_10m"),
         "vmax_10m": _z("Wind gust 10 m", "m/s", "raw", "vmax_10m"),
         "t_2m": _z("Temperature 2 m", "K", "raw", "t_2m"),
         "td_2m": _z("Dew point 2 m", "K", "raw", "td_2m"),
         "tmax_2m": _z("Maximum temperature 2 m", "K", "raw", "tmax_2m"),
         "tmin_2m": _z("Minimum temperature 2 m", "K", "raw", "tmin_2m"),
         "t_g": _z("Ground temperature", "K", "raw", "t_g"),
         "relhum_2m": _z("Relative humidity 2 m", "%", "raw", "relhum_2m"),
         "clct": _z("Cloud cover, total", "%", "raw", "clct"),
         "alb_rad": _z("Albedo", "%", "raw", "alb_rad"),
         "tot_prec": _z("Total precipitation", "kg/m2", "raw", "tot_prec"),
         "prr_gsp": _z("Rain rate, grid scale", "kg/m2/s", "raw", "prr_gsp"),
         "prs_gsp": _z("Snow rate, grid scale", "kg/m2/s", "raw", "prs_gsp"),
         "prg_gsp": _z("Graupel rate, grid scale", "kg/m2/s", "raw", "prg_gsp"),
         "h_snow": _z("Snow depth", "m", "raw", "h_snow"),
         "rho_snow": _z("Snow density", "kg/m3", "raw", "rho_snow"),
     },
     "default_vars": ["wind_speed_10m", "t_2m"]},
    {"id": "icon_d2_rad", "hidden": True, "name": "ICON-D2 radiation", "type": "Forecast", "icon": "forecast",
     "summary": "German weather service model, 2.2 km grid, 15-minute irradiance, one run a day at 09 UTC.",
     "zarr": True, "mask": True, "store": "icon_d2_rad.zarr", "forecast": True, "step_h": 0.25, "lead_unit_h": 1.0 / 60.0,
     "note": "Times are UTC. 'Mean over the step' is the mean of the 15 minutes before run_time + lead_hours (empty at lead 0).",
     "vars": {
         "ghi_interval": _z("Global horizontal irradiance, mean over the step", "W/m2", "interval", "aswdir_s", "aswdifd_s"),
         "dir_interval": _z("Direct horizontal irradiance, mean over the step", "W/m2", "interval", "aswdir_s"),
         "dif_interval": _z("Diffuse horizontal irradiance, mean over the step", "W/m2", "interval", "aswdifd_s"),
         "aswdir_s": _z("Direct horizontal irradiance, mean since run start", "W/m2", "raw", "aswdir_s"),
         "aswdifd_s": _z("Diffuse horizontal irradiance, mean since run start", "W/m2", "raw", "aswdifd_s"),
     },
     "default_vars": ["ghi_interval"]},
    {"id": "ecmwf_wind", "name": "ECMWF wind", "type": "Forecast", "icon": "forecast",
     "summary": "European forecast model, wind and temperature at 10 to 200 m.",
     "table": "ecmwf_wind_sl", "id_col": "grid_id", "time_col": "starttime", "lead_col": "forecasttime", "forecast": True, "step_h": 1.0,
     "points": {"table": "ecmwf_grid_points", "id_col": "grid_id", "lat_col": "latitude", "lon_col": "longitude"},
     "note": "Times are UTC. run_time + lead_hours = the hour a row is valid for.",
     "vars": {
         "wind_speed_10m": _v("Wind speed 10 m", "m/s", "sqrt(u_wind_10m * u_wind_10m + v_wind_10m * v_wind_10m)"),
         "wind_speed_100m": _v("Wind speed 100 m", "m/s", "sqrt(u_wind_100m * u_wind_100m + v_wind_100m * v_wind_100m)"),
         "wind_speed_200m": _v("Wind speed 200 m", "m/s", "sqrt(u_wind_200m * u_wind_200m + v_wind_200m * v_wind_200m)"),
         "u_wind_10m": _v("Wind u component 10 m", "m/s", "u_wind_10m"),
         "v_wind_10m": _v("Wind v component 10 m", "m/s", "v_wind_10m"),
         "u_wind_100m": _v("Wind u component 100 m", "m/s", "u_wind_100m"),
         "v_wind_100m": _v("Wind v component 100 m", "m/s", "v_wind_100m"),
         "u_wind_200m": _v("Wind u component 200 m", "m/s", "u_wind_200m"),
         "v_wind_200m": _v("Wind v component 200 m", "m/s", "v_wind_200m"),
         "friction_velocity": _v("Friction velocity", "m/s", "friction_velocity"),
         "temp_2m": _v("Temperature 2 m", "", "temp_2m"),
         "dew_point_2m": _v("Dew point 2 m", "", "dew_point_2m"),
         "specific_rho": _v("Specific rho", "", "specific_rho"),
     },
     "default_vars": ["wind_speed_100m", "temp_2m"], "sample_units": {"temp_2m": "temp", "dew_point_2m": "temp"}},
    {"id": "ecmwf_solar", "name": "ECMWF solar", "type": "Forecast", "icon": "forecast",
     "summary": "European forecast model, irradiance, temperature and precipitation.",
     "table": "ecmwf_solar", "id_col": "grid_id", "time_col": "starttime", "lead_col": "forecasttime", "forecast": True, "step_h": 1.0,
     "points": {"table": "ecmwf_grid_points", "id_col": "grid_id", "lat_col": "latitude", "lon_col": "longitude"},
     "note": "Times are UTC. Irradiance is the hourly mean (W/m2); *_acc columns are J/m2 since forecast start.",
     "vars": {
         "ssrd": _v("Global horizontal irradiance", "W/m2", "ssrd"),
         "fdir": _v("Direct horizontal irradiance", "W/m2", "fdir"),
         "ssrdc": _v("Clear-sky global irradiance", "W/m2", "ssrdc"),
         "cdir": _v("Clear-sky direct irradiance", "W/m2", "cdir"),
         "ssrc": _v("Clear-sky net irradiance", "W/m2", "ssrc"),
         "tisr": _v("Top-of-atmosphere irradiance", "W/m2", "tisr"),
         "ssrd_acc": _v("Global horizontal irradiation, accumulated", "J/m2", "ssrd_acc"),
         "fdir_acc": _v("Direct horizontal irradiation, accumulated", "J/m2", "fdir_acc"),
         "ssrdc_acc": _v("Clear-sky global irradiation, accumulated", "J/m2", "ssrdc_acc"),
         "cdir_acc": _v("Clear-sky direct irradiation, accumulated", "J/m2", "cdir_acc"),
         "ssrc_acc": _v("Clear-sky net irradiation, accumulated", "J/m2", "ssrc_acc"),
         "tisr_acc": _v("Top-of-atmosphere irradiation, accumulated", "J/m2", "tisr_acc"),
         "tp": _v("Precipitation", "m", "tp"),
         "tp_acc": _v("Precipitation, accumulated", "m", "tp_acc"),
         "t_2m": _v("Temperature 2 m", "", "t_2m"),
         "td_2m": _v("Dew point 2 m", "", "td_2m"),
         "sp": _v("Surface pressure", "", "sp"),
         "fal": _v("Albedo", "-", "fal"),
     },
     "default_vars": ["ssrd", "fdir", "t_2m"], "sample_units": {"t_2m": "temp", "td_2m": "temp", "sp": "pressure"}},
    {"id": "era5_wind", "name": "ERA5 wind", "type": "Reanalysis", "icon": "reanalysis",
     "summary": "Hourly wind, temperature and pressure on the ERA5 grid.",
     "table": "era5", "id_col": "grid_id", "time_col": "ts", "step_h": 1.0,
     "points": {"table": "grid_points", "id_col": "id", "lat_col": "latitude", "lon_col": "longitude"},
     "note": "Times are UTC. Values are instantaneous at the time stamp.",
     "vars": {
         "wind_speed_10m": _v("Wind speed 10 m", "m/s", "wind_speed_10m"),
         "wind_direction_10m": _v("Wind direction 10 m", "deg", "wind_direction_10m"),
         "u_wind_10m": _v("Wind u component 10 m", "m/s", "u_wind_10m"),
         "v_wind_10m": _v("Wind v component 10 m", "m/s", "v_wind_10m"),
         "u_wind_100m": _v("Wind u component 100 m", "m/s", "u_wind_100m"),
         "v_wind_100m": _v("Wind v component 100 m", "m/s", "v_wind_100m"),
         "wind_gust_10m": _v("Wind gust 10 m", "m/s", "wind_gust_10m"),
         "friction_wind": _v("Friction velocity", "m/s", "friction_wind"),
         "temp_2m": _v("Temperature 2 m", "", "temp_2m"),
         "pressure": _v("Pressure", "", "pressure"),
         "dew_point_2m": _v("Dew point 2 m", "", "dew_point_2m"),
     },
     "default_vars": ["wind_speed_10m", "temp_2m"], "sample_units": {"temp_2m": "temp", "dew_point_2m": "temp", "pressure": "pressure"}},
    {"id": "era5_solar", "name": "ERA5 solar", "type": "Reanalysis", "icon": "reanalysis",
     "summary": "Hourly irradiance and cloud fields on the ERA5 solar grid.",
     "table": "era5_solar", "id_col": "grid_id", "time_col": "valid_time", "step_h": 1.0,
     "points": {"table": "era5_solar_grid_points", "id_col": "grid_id", "lat_col": "latitude", "lon_col": "longitude"},
     "note": "Times are UTC and mark the end of the hour. Irradiance is the mean over the hour before the time stamp.",
     "vars": {
         "ghi": _v("Global horizontal irradiance", "W/m2", "ssrd / 3600.0"),
         "bhi": _v("Direct horizontal irradiance", "W/m2", "fdir / 3600.0"),
         "dhi": _v("Diffuse horizontal irradiance", "W/m2", "(ssrd - fdir) / 3600.0"),
         "ghi_clear": _v("Clear-sky global irradiance", "W/m2", "ssrdc / 3600.0"),
         "bhi_clear": _v("Clear-sky direct irradiance", "W/m2", "cdir / 3600.0"),
         "toa": _v("Top-of-atmosphere irradiance", "W/m2", "tisr / 3600.0"),
         "lw_down": _v("Downward longwave radiation", "W/m2", "strd / 3600.0"),
         "lw_down_clear": _v("Clear-sky downward longwave radiation", "W/m2", "strdc / 3600.0"),
         "albedo": _v("Albedo", "-", "fal"),
         "cloud_total": _v("Cloud cover, total", "-", "tcc"),
         "cloud_low": _v("Cloud cover, low", "-", "lcc"),
         "cloud_mid": _v("Cloud cover, middle", "-", "mcc"),
         "cloud_high": _v("Cloud cover, high", "-", "hcc"),
         "water_vapour": _v("Water vapour column", "kg/m2", "tcwv"),
     },
     "default_vars": ["ghi", "dhi", "albedo"]},
    {"id": "cams", "name": "CAMS radiation", "type": "Satellite-derived", "icon": "satellite",
     "summary": "15-minute irradiance at the DWD stations.",
     "table": "cams_station_radiation_15min", "id_col": "station_id", "time_col": "ts", "step_h": 0.25,
     "points": {"table": "cams_neighbour_stations", "id_col": "station_id", "lat_col": "latitude", "lon_col": "longitude"},
     "note": "Times are UTC and mark the end of the 15-minute interval. Irradiance is the mean over that interval.",
     "vars": {
         "ghi": _v("Global horizontal irradiance", "W/m2", "ghi_wh_m2 * 4.0"),
         "ghi_clear": _v("Clear-sky global irradiance", "W/m2", "ghi_clear_wh_m2 * 4.0"),
         "toa": _v("Top-of-atmosphere irradiance", "W/m2", "toa_wh_m2 * 4.0"),
         "reliability": _v("Reliability flag", "-", "reliability"),
     },
     "default_vars": ["ghi", "ghi_clear"]},
]
_BY_ID = {d["id"]: d for d in DATASETS}
_GROUPS = {"icon_d2_sl": "Surface, hourly", "icon_d2_rad": "Radiation, every 15 minutes"}
for _d in DATASETS:
    _d["mask"] = True                                                # a single location is always returned among other real parks
    _d["single_only"] = True                                         # and only single locations can be requested (no area, no whole country)
for _d in DATASETS:                                                  # the combined dataset offers the variables of its parts
    for _pid in _d.get("parts", []):
        for _k, _v in _BY_ID[_pid]["vars"].items():
            _d["vars"][_k] = dict(_v, part=_pid, group=_GROUPS[_pid])

_points_cache: Dict[str, pd.DataFrame] = {}
_zcache: Dict[str, object] = {}
_hidden: Dict[str, dict] = {}        # areas of masked requests, kept in memory only until the job starts
_info_cache: Dict[str, Tuple[float, dict]] = {}


class Area(BaseModel):
    mode: Literal["point", "box", "all"] = "point"
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lon: Optional[float] = Field(default=None, ge=-180, le=180)
    south: Optional[float] = Field(default=None, ge=-90, le=90)
    north: Optional[float] = Field(default=None, ge=-90, le=90)
    west: Optional[float] = Field(default=None, ge=-180, le=180)
    east: Optional[float] = Field(default=None, ge=-180, le=180)


class DownloadRequest(BaseModel):
    dataset: str
    area: Area
    start: str
    end: str
    variables: List[str] = Field(min_length=1, max_length=40)
    format: Literal["csv", "parquet"] = "csv"
    levels: Optional[List[int]] = Field(default=None, max_length=80)      # model datasets: the layers to read
    lead_from: Optional[int] = Field(default=None, ge=0, le=1000)     # forecast datasets: lead times in hours
    lead_to: Optional[int] = Field(default=None, ge=0, le=1000)


# --------------------------------------------------------------------------------------------- database
def _rows(sql: str, params: tuple = ()) -> list:
    if not settings.ERA5_DB_URL:
        raise ValueError("Weather data is not available on this server.")
    pool = core._era5_db()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    finally:
        pool.putconn(conn)


def _points(spec: dict) -> pd.DataFrame:
    """All points of a dataset: columns pid, lat, lon."""
    if spec.get("zarr") and spec["id"] not in _points_cache:
        g = _zstore(spec)
        lat, lon = np.asarray(g["lat"][:], dtype="float64"), np.asarray(g["lon"][:], dtype="float64")
        _points_cache[spec["id"]] = pd.DataFrame({"pid": np.arange(len(lat)), "lat": lat, "lon": lon})
    if spec["id"] not in _points_cache:
        p = spec["points"]
        rows = _rows(f"SELECT {p['id_col']}, {p['lat_col']}, {p['lon_col']} FROM {p['table']} ORDER BY {p['id_col']}")
        _points_cache[spec["id"]] = pd.DataFrame(rows, columns=["pid", "lat", "lon"]).astype({"lat": float, "lon": float})
    return _points_cache[spec["id"]]


def _info(spec: dict) -> dict:
    """Coverage and units of a dataset, looked up at its first point (cheap through the primary key); cached for an hour."""
    hit = _info_cache.get(spec["id"])
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    if spec.get("zarr"):
        g = _zstore(spec)
        init, lead = _z_init(g), _z_lead(spec, g)
        step = float(np.median(np.diff(lead))) if len(lead) > 1 else spec["step_h"]
        out = {"start": init.min().date().isoformat(), "end": init.max().date().isoformat(), "units": {}, "n_points": int(len(_points(spec))),
               "lead_min": int(np.ceil(lead.min())), "lead_max": int(np.floor(lead.max())), "lead_step": step,
               "runs_per_day": max(1.0, round(len(init) / max(1.0, (init.max() - init.min()).total_seconds() / 86400 + 1), 2))}
        if spec.get("layered"):
            out["levels"] = _ml_levels(g)
        _info_cache[spec["id"]] = (time.time(), out)
        return out
    t, i, table = spec["time_col"], spec["id_col"], spec["table"]
    lo, hi = _rows(f"SELECT min({t}), max({t}) FROM {table} WHERE {i} = (SELECT min({i}) FROM {table})")[0]
    units = {}
    for var, kind in (spec.get("sample_units") or {}).items():
        vals = _rows(f"SELECT {spec['vars'][var]['expr']} FROM {table} WHERE {i} = (SELECT min({i}) FROM {table}) "
                     f"AND {spec['vars'][var]['expr']} IS NOT NULL ORDER BY {t} LIMIT 2000")
        m = float(np.mean([r[0] for r in vals])) if vals else 0.0
        units[var] = ("K" if m > 100 else "degC") if kind == "temp" else ("Pa" if m > 2000 else "hPa")
    out = {"start": lo.date().isoformat() if lo else None, "end": hi.date().isoformat() if hi else None, "units": units,
           "n_points": int(len(_points(spec)))}
    if spec.get("forecast") and lo:
        lc = spec["lead_col"]
        first = f"{i} = (SELECT min({i}) FROM {table})"
        leads = [float(r[0]) for r in _rows(f"SELECT {lc} FROM {table} WHERE {first} AND {t} = %s ORDER BY {lc}", (lo,))]
        runs = _rows(f"SELECT count(DISTINCT {t}) FROM {table} WHERE {first} AND {t} >= %s AND {t} < %s", (lo, lo + timedelta(days=7)))[0][0]
        out.update(lead_min=int(leads[0]) if leads else 0, lead_max=int(leads[-1]) if leads else 0,
                   lead_step=max(1.0, leads[1] - leads[0]) if len(leads) > 1 else 1.0,
                   runs_per_day=max(1.0, round(int(runs) / 7.0, 2)))
    _info_cache[spec["id"]] = (time.time(), out)
    return out


def catalogue() -> dict:
    """Datasets with coverage, variables and whether they can be downloaded on this server."""
    out = []
    for d in DATASETS:
        if d.get("hidden"):
            continue
        item = {k: d[k] for k in ("id", "name", "type", "icon", "summary")}
        item.update(ready=bool(d.get("ready", True)), reason=d.get("reason"), note=d.get("note"))
        if item["ready"] and d.get("zarr") and not all((_zdir() / _BY_ID[x]["store"]).exists() for x in d.get("parts", [d["id"]])):
            item.update(ready=False, reason="ICON-D2 data is not available on this server.")
        elif item["ready"] and d.get("single_only") and not _registry_path().exists():
            item.update(ready=False, reason="ICON-D2 data is not available on this server.")
        item["masked"] = bool(d.get("mask"))
        item["single_only"] = bool(d.get("single_only"))
        if item["ready"]:
            try:
                info = _info(d)
                item.update(start=info["start"], end=info["end"], n_points=info["n_points"],
                            step_minutes=int(d["step_h"] * 60),
                            variables=[dict({"id": k, "label": v["label"], "unit": info["units"].get(k, v["unit"])}, **({"group": v["group"]} if v.get("group") else {}))
                                       for k, v in d["vars"].items()],
                            step_label=" / ".join(f"{int(_BY_ID[x]['step_h'] * 60)}" for x in d["parts"]) + " min" if d.get("parts") else None,
                            default_vars=d["default_vars"], forecast=bool(d.get("forecast")))
                if d.get("forecast"):
                    item.update({k: info[k] for k in ("lead_min", "lead_max", "lead_step", "runs_per_day")})
                if d.get("layered"):
                    item["layered"] = True
                    item["levels"] = info["levels"]
            except Exception as exc:  # noqa: BLE001 - the tab shows why a dataset cannot be used
                item.update(ready=False, reason=str(exc) if isinstance(exc, ValueError) else "Weather data is not reachable.")
        out.append(item)
    return {"datasets": out, "formats": list(FORMATS), "max_rows": MAX_ROWS}


# --------------------------------------------------------------------------------------------- requests
def _registry_path() -> Path:
    return _zdir() / "selection" / "parks.csv"


_registry_cache: Dict[Tuple[str, int], list] = {}


def _hav_matrix_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    la1, lo1 = np.radians(lat1)[:, None], np.radians(lon1)[:, None]
    la2, lo2 = np.radians(lat2)[None, :], np.radians(lon2)[None, :]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def _registry_pids(spec: dict) -> list:
    """For every registered park the point of this dataset that lies at it (ICON-D2: its own point, other datasets: the
    nearest grid point or station). Read from selection/parks.csv; points can repeat."""
    path = _registry_path()
    if not path.exists():
        raise ValueError("Single locations cannot be requested on this server.")
    key = (spec["id"], path.stat().st_mtime_ns)
    if key not in _registry_cache:
        pts = _points(spec)
        if spec.get("zarr"):
            pos = pd.read_csv(path, usecols=["point_position"])["point_position"].dropna().astype(int)
            out = [int(x) for x in pos if 0 <= x < len(pts)]
        else:
            parks = pd.read_csv(path, usecols=["lat", "lon"]).dropna()
            la, lo = parks["lat"].to_numpy(float), parks["lon"].to_numpy(float)
            plat, plon, pid = pts["lat"].to_numpy(float), pts["lon"].to_numpy(float), pts["pid"].to_numpy()
            out = []
            for i in range(0, len(la), 2000):
                out += pid[np.argmin(_hav_matrix_km(la[i:i + 2000], lo[i:i + 2000], plat, plon), axis=1)].tolist()
        _registry_cache[key] = out
    return _registry_cache[key]


def _select_masked(spec: dict, area: dict) -> pd.DataFrame:
    """The requested point plus up to DECOYS other points that lie at random registered parks, in random order, so the
    location a company asked for cannot be told from the others. The mix is drawn again for every request."""
    pts = _points(spec)
    if area.get("lat") is None or area.get("lon") is None:
        raise ValueError("Enter a latitude and a longitude.")
    d = core._haversine_km(area["lat"], area["lon"], pts["lat"].values, pts["lon"].values)
    own = pts["pid"].iloc[int(np.argmin(d))]
    own = own.item() if hasattr(own, "item") else own
    cands = _registry_pids(spec)
    rng = secrets.SystemRandom()
    order = list(range(len(cands)))
    rng.shuffle(order)
    chosen, seen = [], {own}
    for i in order:
        pid = cands[i]
        if pid not in seen:
            seen.add(pid)
            chosen.append(pid)
            if len(chosen) >= DECOYS:
                break
    chosen.append(own)
    rng.shuffle(chosen)
    return pts.set_index("pid").loc[chosen].reset_index()


def _select(spec: dict, area: dict) -> pd.DataFrame:
    if spec.get("mask") and area.get("mode") in ("point", "pin"):
        return _select_masked(spec, area)
    pts = _points(spec)
    mode = area["mode"]
    if mode == "all":
        return pts
    if mode == "point":
        if area.get("lat") is None or area.get("lon") is None:
            raise ValueError("Enter a latitude and a longitude.")
        d = core._haversine_km(area["lat"], area["lon"], pts["lat"].values, pts["lon"].values)
        return pts.iloc[[int(np.argmin(d))]]
    if any(area.get(k) is None for k in ("south", "north", "west", "east")):
        raise ValueError("Enter the four edges of the area.")
    if area["south"] > area["north"] or area["west"] > area["east"]:
        raise ValueError("The area edges are in the wrong order.")
    m = pts["lat"].between(area["south"], area["north"]) & pts["lon"].between(area["west"], area["east"])
    if not m.any():
        raise ValueError("No data points inside that area.")
    return pts[m]


def _parse(req: dict) -> dict:
    spec = _BY_ID.get(req.get("dataset"))
    if spec is None:
        raise ValueError("Unknown dataset.")
    if not spec.get("ready", True):
        raise ValueError(f"{spec['name']} is {spec.get('reason') or 'not available'}")
    try:
        start, end = date.fromisoformat(req["start"]), date.fromisoformat(req["end"])
    except (KeyError, ValueError, TypeError):
        raise ValueError("Enter a start and an end date.")
    if end < start:
        raise ValueError("The end date is before the start date.")
    variables = list(dict.fromkeys(req.get("variables") or []))
    bad = [v for v in variables if v not in spec["vars"]]
    if not variables or bad:
        raise ValueError("Choose at least one variable." if not variables else f"Unknown variable: {bad[0]}")
    fmt = req.get("format", "csv")
    if fmt not in FORMATS:
        raise ValueError("Unknown file format.")
    if spec.get("single_only") and (req.get("area") or {}).get("mode") not in ("point", "pin"):
        raise ValueError("ICON-D2 data can only be requested for one location.")
    out = {"spec": spec, "start": start, "end": end, "variables": variables, "format": fmt, "area": req["area"]}
    if spec.get("layered"):
        wanted = [int(x) for x in (req.get("levels") or [])]
        if not wanted:
            raise ValueError("Choose at least one layer.")
        valid = {l["level"] for l in _info(spec)["levels"]}
        bad = [x for x in wanted if x not in valid]
        if bad:
            raise ValueError(f"Unknown layer: {bad[0]}")
        out["levels"] = sorted(set(wanted))
    if spec.get("forecast"):
        info = _info(spec)
        lf = info["lead_min"] if req.get("lead_from") is None else int(req["lead_from"])
        lt = min(24, info["lead_max"]) if req.get("lead_to") is None else int(req["lead_to"])
        if lt < lf:
            raise ValueError("The last lead time is before the first.")
        if lf < info["lead_min"] or lt > info["lead_max"]:
            raise ValueError(f"Lead times must be between {info['lead_min']} and {info['lead_max']} hours.")
        out.update(lead_from=lf, lead_to=lt)
    return out


def _per_point(p: dict) -> int:
    """Rows one point contributes."""
    spec, days = p["spec"], (p["end"] - p["start"]).days + 1
    if spec.get("forecast"):
        info = _info(spec)
        step = info["lead_step"]
        if spec.get("parts"):                                    # a row every 15 minutes only when a radiation variable is chosen
            step = min(_BY_ID[spec["vars"][v]["part"]]["step_h"] for v in p["variables"])
        n_leads = int((p["lead_to"] - p["lead_from"]) / step) + 1
        return max(1, int(days * info["runs_per_day"] * n_leads))
    return max(1, int(days * 24 / spec["step_h"]))


def estimate(req: dict) -> dict:
    p = _parse(req)
    spec = p["spec"]
    pts = _select(spec, p["area"])
    rows = _per_point(p) * len(pts)
    n = len(p["variables"]) * len(p.get("levels") or [0])
    bytes_per_row = (24 + 9 * n) if p["format"] == "csv" else (5 + 3.6 * n)         # rough sizes of the written file
    allowed = rows <= MAX_ROWS
    msg = None if allowed else f"This request is too large ({rows:,} rows, limit {MAX_ROWS:,}). Choose a smaller area or a shorter period."
    return {"points": int(len(pts)), "rows": int(rows), "size_mb": round(rows * bytes_per_row / 1e6, 1), "allowed": allowed, "message": msg}


# --------------------------------------------------------------------------------------------- zarr archive
def _zdir() -> Path:
    return Path(settings.ICON_D2_DIR)


def _zstore(spec: dict):
    path = _zdir() / spec["store"]
    if not path.exists():
        raise ValueError("ICON-D2 data is not available on this server.")
    key = str(path)
    if key not in _zcache:
        import zarr
        _zcache[key] = zarr.open_group(key, mode="r")
    return _zcache[key]


def _z_init(g) -> pd.DatetimeIndex:
    """Forecast run times (UTC). Stored as hours since 2000-01-01, or as datetimes."""
    a = np.asarray(g["init"][:])
    if a.dtype.kind == "M":
        return pd.DatetimeIndex(a).tz_localize("UTC")
    return pd.Timestamp("2000-01-01", tz="UTC") + pd.to_timedelta(a.astype("float64"), unit="h")


def _z_lead(spec: dict, g) -> np.ndarray:
    """Lead times in hours (the surface store counts hours, the radiation store minutes)."""
    a = np.asarray(g["lead"][:])
    if a.dtype.kind == "m":
        return a / np.timedelta64(1, "h")
    return a.astype("float64") * spec["lead_unit_h"]


def _ml_levels(g) -> List[dict]:
    """The model layers of the ML store with approximate heights above ground (lowest first)."""
    nlev = int(g["u"].shape[2])
    ids = np.asarray(g["level"][:])
    h = np.asarray(g["height"][:], dtype="float64")
    if h.ndim == 2:
        h = h if h.shape[0] == nlev else h.T if h.shape[1] == nlev else None
        if h is None:
            raise ValueError("ICON-D2 data has an unexpected layout (height).")
        if np.nanmin(h) >= 40.0:                                  # above sea level: the lowest layer is about 10 m above ground
            h = h - np.nanmin(h, axis=0)[None, :] + 10.0
        h = np.nanmean(h, axis=1)
    elif h.ndim == 1 and h.shape[0] == nlev:
        if h.min() >= 40.0:
            h = h - h.min() + 10.0
    else:
        raise ValueError("ICON-D2 data has an unexpected layout (height).")
    order = np.argsort(h)
    return [{"level": int(ids[i]), "height": int(round(float(h[i])))} for i in order]


def _z_decode(g, name: str, ii: slice, ll: slice, pts: np.ndarray, level=None) -> np.ndarray:
    """Decode raw GRIB codes to values: (R + code * 2**E) * 10**(-D). Shape (runs, leads, points), or (runs, leads, levels,
    points) when `level` (an index array) is given; NaN where a field is missing."""
    if level is None:
        code = np.asarray(g[name].oindex[ii, ll, pts]).astype("float64")
        pack = np.asarray(g[name + "_pack"][ii, ll]).astype("float64")
    else:
        code = np.asarray(g[name].oindex[ii, ll, level, pts]).astype("float64")
        pack = np.asarray(g[name + "_pack"].oindex[ii, ll, level]).astype("float64")
    if pack.ndim < 2 or pack.shape[-1] != 3 or pack.shape[:-1] != code.shape[:pack.ndim - 1]:
        raise ValueError(f"ICON-D2 data has an unexpected layout ({name}).")
    r, e, d = (pack[..., k] for k in range(3))
    while r.ndim < code.ndim:
        r, e, d = r[..., None], e[..., None], d[..., None]
    return (r + code * np.power(2.0, e)) * np.power(10.0, -d)


def _interval_mean(avg: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """Mean over each step from the mean since the start of the run (axis 1 is the lead time); the first lead stays empty."""
    energy = avg * minutes[None, :, None]
    out = np.full_like(avg, np.nan)
    out[:, 1:] = np.diff(energy, axis=1) / np.diff(minutes)[None, :, None]
    return out


def _zarr_layers_frame(spec: dict, p: dict, ids, lat: dict, lon: dict):
    """Model-layer data: one column per input and chosen layer, named <input>_L<layer>."""
    g = _zstore(spec)
    init, lead_h = _z_init(g), _z_lead(spec, g)
    t0 = pd.Timestamp(p["start"], tz="UTC")
    t1 = pd.Timestamp(p["end"], tz="UTC") + pd.Timedelta(days=1)
    im = np.where((init >= t0) & (init < t1))[0]
    lm = np.where((lead_h >= p["lead_from"] - 1e-9) & (lead_h <= p["lead_to"] + 1e-9))[0]
    if not len(im) or not len(lm):
        return None
    ids_all = np.asarray(g["level"][:])
    chosen = sorted((int(np.where(ids_all == L)[0][0]), int(L)) for L in p["levels"])        # (position in the store, layer number)
    li = np.array([c[0] for c in chosen], dtype="int64")
    ii, ll = slice(int(im[0]), int(im[-1]) + 1), slice(int(lm[0]), int(lm[-1]) + 1)
    pts = np.asarray(ids, dtype="int64")
    raw: Dict[str, np.ndarray] = {}

    def get(name):
        if name not in raw:
            raw[name] = _z_decode(g, name, ii, ll, pts, li)
        return raw[name]

    cols = {}
    for v in p["variables"]:
        o = spec["vars"][v]
        a = np.sqrt(get(o["names"][0]) ** 2 + get(o["names"][1]) ** 2) if o["op"] == "wind_speed" else get(o["names"][0])
        for k, (_, layer) in enumerate(chosen):
            cols[f"{v}_L{layer}"] = a[:, :, k, :].transpose(2, 0, 1).reshape(-1)
    runs, leads = init[ii], lead_h[lm]
    ni, nl, npt = len(runs), len(leads), len(pts)
    df = pd.DataFrame({"point_id": np.repeat(pts, ni * nl),
                       "run_time": pd.to_datetime(np.tile(np.repeat(runs.tz_convert("UTC").tz_localize(None).values, nl), npt), utc=True),
                       "lead_hours": np.tile(leads, npt * ni)})
    for name, a in cols.items():
        df[name] = a
    names = list(cols)
    df = df.dropna(subset=names, how="all")
    if df.empty:
        return None
    df["valid_time"] = df["run_time"] + pd.to_timedelta(df["lead_hours"], unit="h")
    df[names] = df[names].astype("float32")
    df["lead_hours"] = df["lead_hours"].astype("float32")
    df.insert(1, "latitude", df["point_id"].map(lat).astype("float32"))
    df.insert(2, "longitude", df["point_id"].map(lon).astype("float32"))
    return df[["point_id", "latitude", "longitude", "run_time", "lead_hours", "valid_time"] + names]


def _zarr_frame(spec: dict, p: dict, ids, lat: dict, lon: dict):
    if spec.get("layered"):
        return _zarr_layers_frame(spec, p, ids, lat, lon)
    if spec.get("parts"):
        frames = []
        for pid in spec["parts"]:
            vs = [v for v in p["variables"] if spec["vars"][v]["part"] == pid]
            if vs:
                f = _zarr_frame(_BY_ID[pid], dict(p, spec=_BY_ID[pid], variables=vs), ids, lat, lon)
                if f is not None:
                    frames.append(f)
        if not frames:
            return None
        keys = ["point_id", "latitude", "longitude", "run_time", "lead_hours", "valid_time"]
        out = frames[0]
        for f in frames[1:]:
            out = out.merge(f, on=keys, how="outer")
        out = out.sort_values(["point_id", "run_time", "lead_hours"], kind="stable")
        return out[keys + p["variables"]].reset_index(drop=True)
    g = _zstore(spec)
    init, lead_h = _z_init(g), _z_lead(spec, g)
    t0 = pd.Timestamp(p["start"], tz="UTC")
    t1 = pd.Timestamp(p["end"], tz="UTC") + pd.Timedelta(days=1)
    im = np.where((init >= t0) & (init < t1))[0]
    lm = np.where((lead_h >= p["lead_from"] - 1e-9) & (lead_h <= p["lead_to"] + 1e-9))[0]
    if not len(im) or not len(lm):
        return None
    ops = [spec["vars"][v] for v in p["variables"]]
    prev = any(o["op"] == "interval" for o in ops) and lm[0] > 0             # the step before the first lead is needed
    l0, l1 = int(lm[0]) - (1 if prev else 0), int(lm[-1]) + 1
    ii, ll = slice(int(im[0]), int(im[-1]) + 1), slice(l0, l1)
    pts = np.asarray(ids, dtype="int64")
    raw: Dict[str, np.ndarray] = {}

    def get(name):
        if name not in raw:
            raw[name] = _z_decode(g, name, ii, ll, pts)
        return raw[name]

    minutes = lead_h[l0:l1] * 60.0
    cols = {}
    for v, o in zip(p["variables"], ops):
        if o["op"] == "wind_speed":
            a = np.sqrt(get(o["names"][0]) ** 2 + get(o["names"][1]) ** 2)
        elif o["op"] == "interval":
            a = _interval_mean(sum(get(n) for n in o["names"]), minutes)
        else:
            a = get(o["names"][0])
        cols[v] = (a[:, 1:] if prev else a).transpose(2, 0, 1).reshape(-1)
    runs, leads = init[ii], lead_h[lm]
    ni, nl, npt = len(runs), len(leads), len(pts)
    df = pd.DataFrame({"point_id": np.repeat(pts, ni * nl),
                       "run_time": pd.to_datetime(np.tile(np.repeat(runs.tz_convert("UTC").tz_localize(None).values, nl), npt), utc=True),
                       "lead_hours": np.tile(leads, npt * ni)})
    for v in p["variables"]:
        df[v] = cols[v]
    df = df.dropna(subset=p["variables"], how="all")
    if df.empty:
        return None
    df["valid_time"] = df["run_time"] + pd.to_timedelta(df["lead_hours"], unit="h")
    df[p["variables"]] = df[p["variables"]].astype("float32")
    df["lead_hours"] = df["lead_hours"].astype("float32")
    df.insert(1, "latitude", df["point_id"].map(lat).astype("float32"))
    df.insert(2, "longitude", df["point_id"].map(lon).astype("float32"))
    return df[["point_id", "latitude", "longitude", "run_time", "lead_hours", "valid_time"] + p["variables"]]


# --------------------------------------------------------------------------------------------- files and metadata
def _dir() -> Path:
    d = storage._root() / "downloads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check(did: str) -> str:
    if not _ID_RE.match(did or ""):
        raise storage.NotFound(did)
    return did


def _meta_path(did: str) -> Path:
    return _dir() / f"{_check(did)}.json"


def _write_meta(meta: dict) -> None:
    with _lock:
        p = _meta_path(meta["id"])
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta))
        tmp.replace(p)


def _read_meta(did: str) -> dict:
    p = _meta_path(did)
    if not p.exists():
        raise storage.NotFound(did)
    return json.loads(p.read_text())


def _update(did: str, **fields) -> dict:
    with _lock:
        meta = _read_meta(did)
        meta.update(fields)
        _write_meta(meta)
        return meta


def create(req: dict) -> str:
    """Validate a request and register it as a queued download. Returns the download id."""
    est = estimate(req)
    if not est["allowed"]:
        raise ValueError(est["message"])
    spec = _BY_ID[req["dataset"]]
    did = storage.new_id()
    if spec.get("mask") and req["area"].get("mode") in ("point", "pin"):   # the location is not saved anywhere, only held in memory for the job
        _hidden[did] = dict(req["area"])
        req = dict(req, area={"mode": "point", "hidden": True})
    _write_meta({"id": did, "dataset": spec["id"], "dataset_name": spec["name"], "request": req, "status": "queued",
                 "created": storage.now_iso(), "rows": est["rows"], "points": est["points"], "job_id": None, "error": None})
    return did


def attach_job(did: str, job_id: str) -> None:
    _update(did, job_id=job_id)


def list_downloads() -> List[dict]:
    items = []
    for p in _dir().glob("*.json"):
        try:
            m = json.loads(p.read_text())
        except ValueError:
            continue
        if m.get("status") in ("queued", "running"):
            job = jobs.manager.get(m.get("job_id") or "", owner_check=True) if m.get("job_id") else None
            if job is None and time.time() - _age(m) > 30:                       # the server restarted while it was running
                m = _update(m["id"], status="error", error="Interrupted by a server restart. Request it again.")
            elif job is not None:
                m = dict(m, progress=job.get("progress"), message=job.get("message"))
        items.append(m)
    return sorted(items, key=lambda m: m.get("created", ""), reverse=True)


def _age(meta: dict) -> float:
    try:
        return datetime.fromisoformat(meta["created"]).timestamp()
    except (KeyError, ValueError):
        return 0.0


def file_path(did: str) -> Tuple[Path, dict]:
    meta = _read_meta(did)
    path = _dir() / f"{did}.{meta.get('file_ext') or meta['request']['format']}"
    if meta.get("status") != "ready" or not path.exists():
        raise storage.NotFound(did)
    return path, meta


def delete(did: str) -> None:
    meta = _read_meta(did)
    if meta.get("status") in ("queued", "running") and time.time() - _age(meta) < 6 * 3600:
        raise ValueError("This download is still being prepared.")
    for suffix in (".json", f".{meta['request']['format']}", ".zip", ".part"):
        p = _dir() / f"{did}{suffix}"
        if p.exists():
            p.unlink()
    shutil.rmtree(_dir() / f"{did}_files", ignore_errors=True)


def _prune() -> None:
    """Keep the newest KEEP finished downloads of the user."""
    done = [m for m in list_downloads() if m.get("status") in ("ready", "error")]
    for m in done[KEEP:]:
        try:
            delete(m["id"])
        except Exception:  # noqa: BLE001 - housekeeping only
            pass


# --------------------------------------------------------------------------------------------- the job
_DROP = ["point_id", "latitude", "longitude", "valid_time"]      # not written to the files: every file holds one location, its name carries the coordinates


class _Writer:
    """Appends frames to one CSV or Parquet file (the file is written as <id>.part and renamed when finished)."""

    def __init__(self, path: Path, fmt: str):
        self.path, self.fmt, self.first, self._pq, self._schema = path, fmt, True, None, None

    def write(self, df: pd.DataFrame) -> None:
        df = df.drop(columns=[c for c in _DROP if c in df.columns])
        if self.fmt == "csv":
            out = df.copy()
            for c in out.columns:
                if pd.api.types.is_datetime64_any_dtype(out[c]):
                    out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            out.to_csv(self.path, mode="w" if self.first else "a", header=self.first, index=False, float_format="%.6g")
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pandas(df, preserve_index=False)
            if self._pq is None:
                self._schema = table.schema
                self._pq = pq.ParquetWriter(str(self.path), self._schema)
            self._pq.write_table(table.cast(self._schema))
        self.first = False

    def close(self) -> None:
        if self._pq is not None:
            self._pq.close()


def run_download(did: str, progress) -> str:
    meta = _update(did, status="running", started=storage.now_iso())
    try:
        request = dict(meta["request"])
        separate = bool((request.get("area") or {}).get("hidden"))        # a hidden single location: one file per location
        if separate:
            area = _hidden.pop(did, None)
            if area is None:
                raise ValueError("This request was lost in a server restart. Request it again.")
            request["area"] = area
        p = _parse(request)
        spec, variables = p["spec"], p["variables"]
        pts = _select(spec, p["area"])
        per_point = _per_point(p)
        fc = bool(spec.get("forecast"))
        per_batch = max(1, BATCH_ROWS // per_point)
        t0 = datetime(p["start"].year, p["start"].month, p["start"].day, tzinfo=timezone.utc)
        t1 = datetime(p["end"].year, p["end"].month, p["end"].day, tzinfo=timezone.utc) + timedelta(days=1)
        sql, extra = "", ()
        if not spec.get("zarr"):
            exprs = ", ".join(f"({spec['vars'][v]['expr']})::float4 AS {v}" for v in variables)
            lead = f", {spec['lead_col']}" if fc else ""
            sql = (f"SELECT {spec['id_col']}, {spec['time_col']}{lead}, {exprs} FROM {spec['table']} "
                   f"WHERE {spec['id_col']} = ANY(%s) AND {spec['time_col']} >= %s AND {spec['time_col']} < %s "
                   + (f"AND {spec['lead_col']} BETWEEN %s AND %s " if fc else "")
                   + f"ORDER BY {spec['id_col']}, {spec['time_col']}" + (f", {spec['lead_col']}" if fc else ""))
            extra = (p["lead_from"], p["lead_to"]) if fc else ()
        ids, lat, lon = pts["pid"].tolist(), dict(zip(pts["pid"], pts["lat"])), dict(zip(pts["pid"], pts["lon"]))

        def fetch(chunk):
            """Rows of some points as a frame, or None when there are none."""
            if spec.get("zarr"):
                return _zarr_frame(spec, p, chunk, lat, lon)
            rows = _rows(sql, (chunk, t0, t1) + extra)
            if not rows:
                return None
            df = pd.DataFrame(rows, columns=["point_id", "run_time" if fc else "time"] + (["lead_hours"] if fc else []) + variables)
            tcol = "run_time" if fc else "time"
            df[tcol] = pd.to_datetime(df[tcol], utc=True)
            df[variables] = df[variables].astype("float32")
            if fc:
                df["lead_hours"] = df["lead_hours"].astype("float32")
                df.insert(3, "valid_time", df["run_time"] + pd.to_timedelta(df["lead_hours"].astype(float), unit="h"))
            df.insert(1, "latitude", df["point_id"].map(lat).astype("float32"))
            df.insert(2, "longitude", df["point_id"].map(lon).astype("float32"))
            return df

        fmt, total_rows, files = p["format"], 0, 0
        if separate:
            out_dir = _dir() / f"{did}_files"
            out_dir.mkdir(exist_ok=True)
            used = set()
            for i, pid in enumerate(ids):
                progress(min(0.95, i / len(ids)), f"Preparing location {i + 1} of {len(ids)}")
                df = fetch([pid])
                if df is None:
                    continue
                name = f"{spec['id']}_lat{float(lat[pid]):.3f}_lon{float(lon[pid]):.3f}_{p['start']}_{p['end']}"
                while name in used:
                    name += "_b"
                used.add(name)
                w = _Writer(out_dir / f"{name}.{fmt}", fmt)
                try:
                    w.write(df)
                finally:
                    w.close()
                total_rows += len(df)
                files += 1
            if not files:
                raise ValueError("There is no data for this area and period.")
            progress(0.97, "Packing the files")
            tmp = _dir() / f"{did}.part"
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED if fmt == "csv" else zipfile.ZIP_STORED) as z:
                for f in sorted(out_dir.iterdir()):
                    z.write(f, f.name)
            shutil.rmtree(out_dir, ignore_errors=True)
            final, ext = _dir() / f"{did}.zip", "zip"
            tmp.replace(final)
        else:
            part = _dir() / f"{did}.part"
            writer = _Writer(part, fmt)
            try:
                for b in range(0, len(ids), per_batch):
                    chunk = ids[b:b + per_batch]
                    progress(min(0.97, b / len(ids)), f"Reading points {b + 1} to {b + len(chunk)} of {len(ids)}")
                    df = fetch(chunk)
                    if df is None:
                        continue
                    writer.write(df)
                    total_rows += len(df)
            finally:
                writer.close()
            if total_rows == 0:
                part.unlink(missing_ok=True)
                raise ValueError("There is no data for this area and period.")
            final, ext = _dir() / f"{did}.{fmt}", fmt
            part.replace(final)
        _update(did, status="ready", rows=total_rows, size_bytes=final.stat().st_size, finished=storage.now_iso(),
                file_ext=ext, files=files or None)
        _prune()
        progress(1.0, "Ready")
        return did
    except Exception as exc:  # noqa: BLE001 - shown in the list of downloads
        (_dir() / f"{did}.part").unlink(missing_ok=True)
        shutil.rmtree(_dir() / f"{did}_files", ignore_errors=True)
        _update(did, status="error", error=str(exc) or exc.__class__.__name__)
        raise
