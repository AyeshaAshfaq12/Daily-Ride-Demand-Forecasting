"""Central configuration for the bike-share demand forecasting project.

Every path, URL, coordinate, date, and hyperparameter used anywhere in the
pipeline lives here. Other modules import from this file and never hardcode
their own copies.
"""

from pathlib import Path

# --- System under study -----------------------------------------------------

SYSTEM_NAME = "Capital Bikeshare"

# --- Trip data source (Capital Bikeshare public S3 bucket) ------------------

BUCKET_URL = "https://s3.amazonaws.com/capitalbikeshare-data/"
TRIP_FILE_REGEX = r"^(\d{6})-capitalbikeshare-tripdata\.zip$"

# Inclusive year-month range of trip files to use. The start avoids the
# pre-2020 schema break. None for the end means "auto-detect the latest
# complete month present in the bucket listing".
START_YEAR_MONTH = "202201"
END_YEAR_MONTH: str | None = None

# --- Weather data source (Open-Meteo, keyless) ------------------------------

CITY_LAT = 38.90
CITY_LON = -77.04
TIMEZONE = "America/New_York"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
]

# Subset of the daily variables fed to Prophet as external regressors.
REGRESSORS = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max"]

# --- Modelling and evaluation windows ---------------------------------------

TEST_DAYS = 90
FORWARD_HORIZON_DAYS = 14
RANDOM_SEED = 42

# Rolling cross-validation windows for prophet.diagnostics.cross_validation.
CV_INITIAL = "730 days"
CV_PERIOD = "90 days"
CV_HORIZON = "30 days"

# --- Paths (all relative to the project root, never absolute) ---------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_EXTERNAL = PROJECT_ROOT / "data" / "external"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

DAILY_DEMAND_PATH = DATA_PROCESSED / "daily_demand.parquet"
MODEL_FRAME_PATH = DATA_PROCESSED / "model_frame.parquet"
WEATHER_ARCHIVE_CSV = DATA_EXTERNAL / "weather_archive.csv"
WEATHER_ARCHIVE_JSON = DATA_EXTERNAL / "weather_archive.json"
WEATHER_FORECAST_CSV = DATA_EXTERNAL / "weather_forecast.csv"
MODEL_PATH = MODELS_DIR / "prophet_model.json"

for _dir in (DATA_RAW, DATA_EXTERNAL, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
