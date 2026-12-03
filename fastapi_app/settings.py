"""Central configuration (paths, limits). Override with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "fastapi_app" / "data"      # weather, solar and master data (a read-only volume in Docker)
# The dashboard has its own config (wind and PV parameters, turbine files, feature names), separate from the configs of
# the other data generation. SYNTH_RE_CONFIG points to another file.
CONFIG_PATH = Path(os.environ.get("SYNTH_RE_CONFIG") or PROJECT_ROOT / "fastapi_app" / "dashboard_config.yaml")
GRID_DIR = Path(os.environ.get("SYNTH_RE_ERA5_DIR") or DATA_DIR / "parquet" / "grid_points")   # ERA5 weather files
# Optional: read the ERA5 grid points from PostgreSQL instead of GRID_DIR (see utils/import_era5_to_postgres.py).
# Example: postgresql://era5_user:PASSWORD@localhost:5432/era5. Unset = parquet files, as before.
ERA5_DB_URL = os.environ.get("SYNTH_RE_ERA5_DB_URL") or None
# Optional local NWP archive, one folder per model (not offered in the form)
NWP_DIRS = {
    "icon_d2": DATA_DIR / "parquet" / "grid_points_icon_d2",
    "ecmwf": DATA_DIR / "parquet" / "grid_points_ecmwf",
}
SOLAR_DIR = DATA_DIR / "solar"
# Optional ERA5 solar inputs per station (Station_<id>.parquet): irradiance folder + a folder with temperature and wind.
# When SYNTH_RE_ERA5_SOLAR_DIR is set, PV power is generated from these instead of the measured station csv files.
# SYNTH_RE_SOLAR_SOURCE=measured switches back to the measured station csv files even when the ERA5 folders are set.
_ERA5_SOLAR_ON = os.environ.get("SYNTH_RE_SOLAR_SOURCE", "era5").strip().lower() != "measured"
SOLAR_ERA5_DIR = Path(os.environ["SYNTH_RE_ERA5_SOLAR_DIR"]) if os.environ.get("SYNTH_RE_ERA5_SOLAR_DIR") and _ERA5_SOLAR_ON else None
MET_ERA5_DIR = Path(os.environ["SYNTH_RE_ERA5_MET_DIR"]) if os.environ.get("SYNTH_RE_ERA5_MET_DIR") else None

# Where scenarios and generated results are persisted (survives restarts).
STORAGE_DIR = Path(os.environ.get("SYNTH_RE_STORAGE_DIR", PROJECT_ROOT / "fastapi_app" / "storage"))

# Login is always on: every request needs a signed-in user and each user gets a private storage folder.
# (SYNTH_RE_AUTH=0 switches it off, e.g. for quick experiments; no variable is needed otherwise.)
AUTH_ENABLED = os.environ.get("SYNTH_RE_AUTH", "1").strip().lower() in ("1", "true", "yes", "on")
SESSION_HOURS = float(os.environ.get("SYNTH_RE_SESSION_HOURS", "12"))

# Sub-path the app is served under behind a reverse proxy, e.g. SYNTH_RE_BASE_PATH=/synthetic-dashboard (the proxy strips it before
# forwarding). Empty = served at the root, as locally.
_base = os.environ.get("SYNTH_RE_BASE_PATH", "").strip().strip("/")
BASE_PATH = f"/{_base}" if _base else ""

MAX_RESULTS_IN_MEMORY = int(os.environ.get("SYNTH_RE_MAX_RESULTS_IN_MEMORY", "8"))
JOB_WORKERS = int(os.environ.get("SYNTH_RE_JOB_WORKERS", "3"))        # data generation runs at the same time
TRAIN_WORKERS = int(os.environ.get("SYNTH_RE_TRAIN_WORKERS", "1"))    # pre-training / fine-tuning runs at the same time
DOWNLOAD_WORKERS = int(os.environ.get("SYNTH_RE_DOWNLOAD_WORKERS", "1"))   # weather downloads prepared at the same time
# ICON-D2 forecasts as Zarr stores (icon_d2_sl.zarr, icon_d2_rad.zarr); mounted at /zarr in Docker (see compose.yaml)
ICON_D2_DIR = Path(os.environ.get("SYNTH_RE_ICON_D2_DIR", "/zarr"))
# HTML reports of PV parks (SEL<number>.html); mounted at /reports in Docker (see compose.yaml)
REPORTS_DIR = Path(os.environ.get("SYNTH_RE_REPORTS_DIR", "/reports"))
# Optional GPU server (e.g. over Tailscale): neural-network training (GRU / TCN / TFT) runs there when it answers; otherwise
# it runs here. Example: SYNTH_RE_GPU_URL=http://100.64.0.12:9000  SYNTH_RE_GPU_TOKEN=<same secret as on the GPU server>
GPU_URL = (os.environ.get("SYNTH_RE_GPU_URL") or "").strip().rstrip("/") or None
GPU_TOKEN = os.environ.get("SYNTH_RE_GPU_TOKEN") or ""
MAX_TURBINES = 200
