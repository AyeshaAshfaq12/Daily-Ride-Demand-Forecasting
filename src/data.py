"""Trip loading and aggregation to a daily demand series.

Reads the extracted trip CSVs (only the ``started_at`` column, for memory),
counts rides per day, and produces a gap-free daily series persisted as
parquet. Run as a script with ``python -m src.data``.
"""

import logging

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# Longest run of consecutive missing days we are willing to interpolate.
# Anything longer stays visible as NaN so a data problem is never papered over.
MAX_INTERPOLATED_GAP_DAYS = 2


def load_trips() -> pd.DataFrame:
    """Load ride start timestamps from every extracted trip CSV.

    Reads only the ``started_at`` column of each file to keep memory bounded,
    parses it to datetime (coercing malformed rows to NaT and dropping them),
    and concatenates across files.

    Returns:
        Single-column DataFrame with datetime column ``started_at``.

    Raises:
        FileNotFoundError: If no trip CSVs exist in ``data/raw/``.
    """
    csv_paths = sorted(config.DATA_RAW.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No trip CSVs in {config.DATA_RAW}. Run 'python -m src.download' first."
        )
    parts = []
    for path in csv_paths:
        frame = pd.read_csv(path, usecols=["started_at"])
        frame["started_at"] = pd.to_datetime(frame["started_at"], errors="coerce", format="mixed")
        bad = frame["started_at"].isna().sum()
        if bad:
            logger.warning("%s: dropped %d unparseable started_at rows", path.name, bad)
            frame = frame.dropna(subset=["started_at"])
        parts.append(frame)
    trips = pd.concat(parts, ignore_index=True)
    logger.info("Loaded %d trips from %d files", len(trips), len(csv_paths))
    return trips


def aggregate_daily_demand(trips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trip records to a gap-free daily ride-count series.

    Counts rides per calendar day, then reindexes to a complete daily range
    across the observed span so silent gaps cannot hide. A truly missing day
    in a system of this size is a data issue, not a zero-demand day, so a
    forward fill would be wrong. Isolated gaps (at most
    ``MAX_INTERPOLATED_GAP_DAYS`` consecutive days) are linearly interpolated
    and logged; longer gaps are left as NaN and reported loudly.

    Args:
        trips: DataFrame with a datetime ``started_at`` column.

    Returns:
        DataFrame with columns ``ds`` (datetime, daily) and ``y`` (ride count).

    Raises:
        ValueError: If the input is empty or counts come out negative.
    """
    if trips.empty:
        raise ValueError("No trips to aggregate")
    daily = trips["started_at"].dt.floor("D").value_counts().sort_index().rename("y").to_frame()
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_index)
    missing = daily["y"].isna()
    if missing.any():
        gap_ids = (~missing).cumsum()[missing]
        gap_lengths = gap_ids.value_counts()
        isolated = gap_lengths[gap_lengths <= MAX_INTERPOLATED_GAP_DAYS]
        logger.warning(
            "%d missing days in the daily series (%d gaps, %d short enough to interpolate)",
            int(missing.sum()),
            len(gap_lengths),
            len(isolated),
        )
        daily["y"] = daily["y"].interpolate(limit=MAX_INTERPOLATED_GAP_DAYS, limit_area="inside")
        for day in daily.index[missing & daily["y"].notna()]:
            logger.warning(
                "Interpolated missing day %s -> %.0f rides", day.date(), daily.at[day, "y"]
            )
        still_missing = daily["y"].isna()
        if still_missing.any():
            logger.error(
                "%d days remain missing after interpolation: %s",
                int(still_missing.sum()),
                [d.date().isoformat() for d in daily.index[still_missing]],
            )
    if (daily["y"].dropna() < 0).any():
        raise ValueError("Negative ride counts after aggregation, input data is corrupt")
    result = daily.rename_axis("ds").reset_index()
    logger.info(
        "Daily demand: %d days from %s to %s",
        len(result),
        result["ds"].min().date(),
        result["ds"].max().date(),
    )
    return result


def build_daily_demand() -> pd.DataFrame:
    """Build (or reuse) the daily demand parquet.

    Idempotent: when ``daily_demand.parquet`` is newer than every raw CSV,
    it is read back instead of being recomputed.

    Returns:
        The daily demand frame with columns ``ds`` and ``y``.
    """
    csv_paths = list(config.DATA_RAW.glob("*.csv"))
    target = config.DAILY_DEMAND_PATH
    if target.exists() and csv_paths:
        newest_raw = max(p.stat().st_mtime for p in csv_paths)
        if target.stat().st_mtime >= newest_raw:
            logger.info("Reusing existing %s", target.name)
            return pd.read_parquet(target)
    daily = aggregate_daily_demand(load_trips())
    daily.to_parquet(target, index=False)
    logger.info("Wrote %s (%d rows)", target.name, len(daily))
    return daily


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    build_daily_demand()
