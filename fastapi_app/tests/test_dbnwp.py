"""ICON-D2 (Zarr) and ECMWF (database) weather sources: decoding, nearest points, latest-run choice (data is faked)."""
import sys
import types
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi_app import dbnwp, nwp, settings, weather  # noqa: E402


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def __getitem__(self, k):
        return self.a[k]

    @property
    def shape(self):
        return self.a.shape

    @property
    def oindex(self):
        outer = self

        class _O:
            def __getitem__(self, k):                          # orthogonal indexing: one index per axis
                a = outer.a
                for axis, idx in enumerate(k):
                    a = a[(slice(None),) * axis + (idx,)]
                return a
        return _O()


def _init_hours(n):
    t0 = pd.Timestamp("2000-01-01", tz="UTC")
    return np.array([(pd.Timestamp("2024-01-01 09:00", tz="UTC") + pd.Timedelta(days=d) - t0).total_seconds() / 3600 for d in range(n)])


def _store(leads, n_init=4, n_pts=4):
    return {"init": _Arr(_init_hours(n_init)), "lead": _Arr(leads), "lat": _Arr(np.linspace(48, 51, n_pts)), "lon": _Arr(np.full(n_pts, 9.0))}


def _field(store, name, value, n_init=4, n_pts=4, packed=False):
    n_lead = len(store["lead"].a)
    store[name] = _Arr(np.full((n_init, n_lead, n_pts), value, "uint16"))
    pack = np.zeros((n_init, n_lead, 3))
    pack[..., 2] = 1 if packed else 0
    store[name + "_pack"] = _Arr(pack)


def _fake_zarr(tmp_path):
    sl = _store(np.arange(0, 49))
    for n, v in (("u_10m", 50), ("v_10m", 0), ("vmax_10m", 90), ("t_2m", 2800), ("td_2m", 2700), ("relhum_2m", 80), ("clct", 60)):
        _field(sl, n, v, packed=n in ("u_10m", "v_10m", "vmax_10m", "t_2m", "td_2m"))        # packed: value = code / 10
    rad = _store(np.arange(0, 49 * 60 + 1, 15))                                                # minutes
    n_lead = len(rad["lead"].a)
    mean = (np.arange(n_lead) * 0 + 200).astype("uint16")                                      # mean since run start: constant 200 W/m2
    rad["aswdir_s"] = _Arr(np.tile(mean[None, :, None], (4, 1, 4)))
    rad["aswdifd_s"] = _Arr(np.tile((mean // 4)[None, :, None], (4, 1, 4)))
    for n in ("aswdir_s", "aswdifd_s"):
        rad[n + "_pack"] = _Arr(np.zeros((4, n_lead, 3)))
    ml = _store(np.arange(0, 49))
    n_lev = 8
    ml["height"] = _Arr([10, 37, 70, 110, 160, 230, 310, 400])
    ml["level"] = _Arr(np.arange(n_lev))
    for n, codes, packed in (("u", (10 + np.arange(n_lev) * 10), True), ("v", np.zeros(n_lev), True), ("p", np.full(n_lev, 9000), False)):
        ml[n] = _Arr(np.tile(codes.astype("uint16")[None, None, :, None], (4, 49, 1, 4)))
        pk = np.zeros((4, 49, n_lev, 3))
        pk[..., 2] = 1 if packed else 0                         # u, v: value = code / 10
        if n == "p":
            pk[..., 0] = 90000.0                                # p = 90000 + 9000
        ml[n + "_pack"] = _Arr(pk)
    (tmp_path / "icon_d2_ml.zarr").mkdir()
    (tmp_path / "icon_d2_sl.zarr").mkdir()
    (tmp_path / "icon_d2_rad.zarr").mkdir()
    mod = types.ModuleType("zarr")
    mod.open_group = lambda path, mode="r": ml if "_ml" in path else sl if "_sl" in path else rad
    return mod


def test_icon_d2_zarr(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "zarr", _fake_zarr(tmp_path))
    monkeypatch.setattr(settings, "ICON_D2_DIR", tmp_path)
    weather._zcache.clear(), weather._points_cache.clear(), weather._info_cache.clear(), dbnwp._load.cache_clear()
    assert dbnwp.active()
    src = {s["id"]: s for s in nwp.sources()}["srv_icon_d2"]
    assert src["available"] and src["points"] == 4 and src["lead"]["max"] == 48 and "shortwave_radiation" in src["features"]
    wx, note = nwp.weather_for("srv_icon_d2", {"params": {"lat": 48.0, "lon": 9.0}}, (12, 36))
    assert note["grid_points"] >= 1 and note["distance_km"] < 1
    assert abs(wx["wind_speed_10m"].iloc[0] - 5.0) < 1e-6 and abs(wx["temp_2m"].iloc[0] - 280.0) < 1e-6
    assert abs(wx["dew_point_2m"].iloc[0] - 270.0) < 1e-6 and wx["relative_humidity_2m"].iloc[0] == 80 and wx["cloud_cover"].iloc[0] == 60
    assert abs(wx["wind_gust_10m"].iloc[0] - 9.0) < 1e-6
    assert abs(wx["wind_speed_100m"].iloc[0] - 3.75) < 1e-6          # between 70 m (3.0 m/s) and 110 m (4.0 m/s)
    assert abs(wx["wind_speed_200m"].iloc[0] - (5.0 + 40.0 / 70.0)) < 1e-6
    assert wx["pressure"].iloc[0] == 99000.0
    # the stored mean since run start is constant (direct 200, diffuse 50 W/m2), so every hourly mean equals it
    assert abs(wx["direct_radiation"].iloc[0] - 200.0) < 1e-6 and abs(wx["diffuse_radiation"].iloc[0] - 50.0) < 1e-6
    assert abs(wx["shortwave_radiation"].iloc[0] - 250.0) < 1e-6
    # window 12..36 h of a 09 UTC run covers every hour from 21:00 on; several days chain without gaps
    d = wx.index.to_series().diff().dropna()
    assert (d == timedelta(hours=1)).all()
    far = None
    try:
        nwp.weather_for("srv_icon_d2", {"params": {"lat": 40.0, "lon": 9.0}}, (12, 36))
    except ValueError as exc:
        far = str(exc)
    assert far and "km" in far


class _Cur:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=()):
        self.sql, self.params = sql, params

    def fetchall(self):
        s = self.sql
        if "FROM ecmwf_grid_points" in s:
            return [(1, 48.0, 9.0), (2, 49.0, 9.0), (3, 50.0, 9.0)]
        if "min(starttime), max(starttime)" in s:
            return [(pd.Timestamp("2024-01-01", tz="UTC").to_pydatetime(), pd.Timestamp("2024-01-05 12:00", tz="UTC").to_pydatetime())]
        if "SELECT forecasttime FROM" in s:
            return [(float(k),) for k in range(0, 58)]
        if "count(DISTINCT starttime)" in s:
            return [(14,)]
        if "LIMIT 2000" in s:
            return [(280.0,)]
        ids, lo, hi = self.params
        runs = [pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(hours=12 * k) for k in range(8)]
        rows = []
        for i in ids:
            for t in runs:
                for lead in range(int(lo), int(hi) + 1):
                    if "FROM ecmwf_wind_sl" in s:
                        rows.append((i, t.to_pydatetime(), float(lead), 3.0, 4.0, 6.0, 8.0, 7.0, 9.0, 280.0, 270.0))
                    else:
                        rows.append((i, t.to_pydatetime(), float(lead), None if lead == 0 else 3_600_000.0, None if lead == 0 else 1_440_000.0, 99000.0))
        return rows


class _Conn:
    def cursor(self):
        return _Cur()


class _Pool:
    def getconn(self):
        return _Conn()

    def putconn(self, c):
        pass


def test_ecmwf_database(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "ERA5_DB_URL", "postgresql://x")
    monkeypatch.setattr(settings, "ICON_D2_DIR", tmp_path)                     # no zarr folder here
    monkeypatch.setattr(weather.core, "_era5_db", lambda: _Pool())
    weather._zcache.clear(), weather._points_cache.clear(), weather._info_cache.clear(), dbnwp._load.cache_clear()
    assert dbnwp.active()
    srcs = {s["id"]: s for s in nwp.sources()}
    assert srcs["srv_ecmwf"]["available"] and srcs["srv_ecmwf"]["points"] == 3
    assert not srcs["srv_icon_d2"]["available"] and "not available" in srcs["srv_icon_d2"]["reason"]
    wx, note = nwp.weather_for("srv_ecmwf", {"params": {"lat": 48.0, "lon": 9.0}}, (12, 36))
    assert abs(wx["wind_speed_100m"].iloc[0] - 10.0) < 1e-6 and abs(wx["wind_speed_200m"].iloc[0] - np.hypot(7, 9)) < 1e-6
    assert abs(wx["shortwave_radiation"].iloc[0] - 1000.0) < 1e-6 and abs(wx["direct_radiation"].iloc[0] - 400.0) < 1e-6
    assert abs(wx["diffuse_radiation"].iloc[0] - 600.0) < 1e-6 and wx["pressure"].iloc[0] == 99000.0
    assert wx["temp_2m"].iloc[0] == 280.0
    assert note["lead_from"] == 12 and note["lead_to"] == 36
    multi, notes = nwp.weather_multi(["srv_ecmwf"], {"params": {"lat": 48.0, "lon": 9.0}}, (12, 36))
    assert "srv_ecmwf:temp_2m" in multi.columns and len(notes) == 1
