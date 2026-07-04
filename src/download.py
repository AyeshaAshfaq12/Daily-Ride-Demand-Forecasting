"""Data acquisition: trip-file discovery and download, weather archive and forecast pulls.

All downloads are idempotent. Files already on disk are skipped, so re-running
the module is cheap and safe. Run as a script with ``python -m src.download``.
"""

import io
import json
import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src import config

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 60
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _year_month_range_end() -> str:
    """Return the configured end year-month, or the latest possible complete month.

    Returns:
        A ``YYYYMM`` string. When ``END_YEAR_MONTH`` is None, the previous
        calendar month relative to today, since the current month is never
        complete.
    """
    if config.END_YEAR_MONTH is not None:
        return config.END_YEAR_MONTH
    today = date.today()
    prev_year, prev_month = (
        (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    )
    return f"{prev_year}{prev_month:02d}"


def list_available_trip_files() -> list[str]:
    """Discover trip zip files in the Capital Bikeshare bucket for the configured range.

    Fetches the S3 bucket XML listing (following pagination markers), parses
    the ``<Key>`` entries against ``TRIP_FILE_REGEX``, and keeps keys whose
    year-month falls inside ``[START_YEAR_MONTH, END_YEAR_MONTH]``. If the
    listing fetch fails, falls back to constructing candidate URLs month by
    month and probing each with a HEAD request.

    Returns:
        Sorted list of zip file keys (file names, not full URLs).
    """
    pattern = re.compile(config.TRIP_FILE_REGEX)
    end_ym = _year_month_range_end()
    try:
        keys = _list_bucket_keys()
    except requests.RequestException as exc:
        logger.warning("Bucket listing failed (%s), falling back to month-by-month probing", exc)
        return _probe_monthly_files(end_ym)
    selected = []
    for key in keys:
        match = pattern.match(key)
        if match and config.START_YEAR_MONTH <= match.group(1) <= end_ym:
            selected.append(key)
    if not selected:
        raise RuntimeError(
            f"No trip files found in bucket listing for range "
            f"{config.START_YEAR_MONTH}..{end_ym}"
        )
    return sorted(selected)


def _list_bucket_keys() -> list[str]:
    """Fetch every object key from the bucket listing, following pagination.

    Returns:
        All object keys in the bucket.

    Raises:
        requests.RequestException: If any listing page cannot be fetched.
    """
    keys: list[str] = []
    marker: str | None = None
    while True:
        params = {"marker": marker} if marker else {}
        resp = requests.get(config.BUCKET_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        page_keys = [el.text for el in root.iter(f"{_S3_NS}Key") if el.text]
        keys.extend(page_keys)
        truncated = root.find(f"{_S3_NS}IsTruncated")
        if truncated is not None and truncated.text == "true" and page_keys:
            marker = page_keys[-1]
        else:
            return keys


def _probe_monthly_files(end_ym: str) -> list[str]:
    """Construct monthly file names for the range and keep those that exist.

    Args:
        end_ym: Inclusive end of the range as ``YYYYMM``.

    Returns:
        Sorted list of zip file keys that answered a HEAD request with 200.
    """
    keys = []
    year, month = int(config.START_YEAR_MONTH[:4]), int(config.START_YEAR_MONTH[4:])
    while f"{year}{month:02d}" <= end_ym:
        key = f"{year}{month:02d}-capitalbikeshare-tripdata.zip"
        resp = requests.head(config.BUCKET_URL + key, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            keys.append(key)
        else:
            logger.info("Skipping %s (HTTP %d)", key, resp.status_code)
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    return sorted(keys)


def download_trip_files() -> None:
    """Download and extract every discovered trip zip into ``data/raw/``.

    Idempotent: a zip whose CSVs are already extracted is skipped entirely.
    ``__MACOSX`` folders and hidden entries inside the archives are ignored.
    """
    keys = list_available_trip_files()
    logger.info("%d trip files in range", len(keys))
    for key in tqdm(keys, desc="trip files", unit="file"):
        marker = config.DATA_RAW / f"{key}.extracted"
        if marker.exists():
            continue
        url = config.BUCKET_URL + key
        resp = requests.get(url, timeout=REQUEST_TIMEOUT * 5)
        resp.raise_for_status()
        extracted = _extract_csvs(resp.content, key)
        marker.write_text("\n".join(extracted), encoding="utf-8")
        logger.info("Downloaded and extracted %s (%d csv files)", key, len(extracted))


def _extract_csvs(zip_bytes: bytes, key: str) -> list[str]:
    """Extract the CSV members of a trip zip into ``data/raw/``.

    Args:
        zip_bytes: Raw bytes of the downloaded zip archive.
        key: Zip file name, used for error messages.

    Returns:
        Names of the extracted CSV files.

    Raises:
        RuntimeError: If the archive contains no usable CSV.
    """
    extracted = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            name = member.rsplit("/", 1)[-1]
            if (
                not member.lower().endswith(".csv")
                or member.startswith("__MACOSX")
                or name.startswith(".")
            ):
                continue
            target = config.DATA_RAW / name
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(name)
    if not extracted:
        raise RuntimeError(f"No CSV found inside {key}")
    return extracted


def download_weather_archive(start_date: str, end_date: str) -> None:
    """Fetch the Open-Meteo historical daily weather for the given range.

    Saves the raw JSON response and a tidy CSV to ``data/external/``. Skips
    the network call when the existing CSV already covers the requested range.

    Args:
        start_date: Inclusive range start, ``YYYY-MM-DD``.
        end_date: Inclusive range end, ``YYYY-MM-DD``.
    """
    if config.WEATHER_ARCHIVE_CSV.exists():
        existing = pd.read_csv(config.WEATHER_ARCHIVE_CSV, parse_dates=["date"])
        if existing["date"].min() <= pd.Timestamp(start_date) and existing[
            "date"
        ].max() >= pd.Timestamp(end_date):
            logger.info("Weather archive already covers %s..%s, skipping", start_date, end_date)
            return
    params = {
        "latitude": config.CITY_LAT,
        "longitude": config.CITY_LON,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(config.WEATHER_DAILY_VARS),
        "timezone": config.TIMEZONE,
    }
    resp = requests.get(config.ARCHIVE_URL, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()
    config.WEATHER_ARCHIVE_JSON.write_text(json.dumps(payload), encoding="utf-8")
    _daily_payload_to_csv(payload, config.WEATHER_ARCHIVE_CSV)
    logger.info("Weather archive saved for %s..%s", start_date, end_date)


def download_weather_forecast() -> None:
    """Fetch the Open-Meteo daily forecast for the forward horizon.

    Always refreshes, because forecasts change from day to day. Saves a tidy
    CSV to ``data/external/weather_forecast.csv``.
    """
    params = {
        "latitude": config.CITY_LAT,
        "longitude": config.CITY_LON,
        "daily": ",".join(config.WEATHER_DAILY_VARS),
        "timezone": config.TIMEZONE,
        "forecast_days": config.FORWARD_HORIZON_DAYS,
    }
    resp = requests.get(config.FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    _daily_payload_to_csv(resp.json(), config.WEATHER_FORECAST_CSV)
    logger.info("Weather forecast saved (%d days)", config.FORWARD_HORIZON_DAYS)


def _daily_payload_to_csv(payload: dict, target: Path) -> None:
    """Convert an Open-Meteo ``daily`` payload block to a tidy CSV.

    Args:
        payload: Parsed JSON response containing a ``daily`` mapping.
        target: Path the CSV is written to.

    Raises:
        KeyError: If the payload has no ``daily`` block (unexpected response).
    """
    daily = payload["daily"]
    frame = pd.DataFrame(daily).rename(columns={"time": "date"})
    frame["date"] = pd.to_datetime(frame["date"])
    frame.to_csv(target, index=False)


def ensure_data() -> None:
    """Download everything the pipeline needs (trips, weather archive, forecast).

    Idempotent apart from the weather forecast, which always refreshes. The
    archive range is derived from the configured trip range, so the weather
    always covers the demand series.
    """
    download_trip_files()
    end_ym = _year_month_range_end()
    archive_start = f"{config.START_YEAR_MONTH[:4]}-{config.START_YEAR_MONTH[4:]}-01"
    archive_end = pd.Period(end_ym, freq="M").end_time.date().isoformat()
    download_weather_archive(archive_start, archive_end)
    download_weather_forecast()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ensure_data()
