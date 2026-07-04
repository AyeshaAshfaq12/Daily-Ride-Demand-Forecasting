"""Feature assembly: join daily demand with weather to build the model frame.

Holidays are intentionally not added here. Prophet's
``add_country_holidays("US")`` handles them inside the model.
"""

import logging

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# Longest run of consecutive missing regressor days we interpolate.
MAX_INTERPOLATED_GAP_DAYS = 3


def load_weather() -> pd.DataFrame:
    """Load the historical weather archive as a daily frame keyed by ``ds``.

    Returns:
        DataFrame with datetime column ``ds`` and the ``WEATHER_DAILY_VARS``.

    Raises:
        FileNotFoundError: If the archive CSV has not been downloaded.
        ValueError: If expected weather columns are absent.
    """
    path = config.WEATHER_ARCHIVE_CSV
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run 'python -m src.download' first.")
    weather = pd.read_csv(path, parse_dates=["date"]).rename(columns={"date": "ds"})
    missing_cols = set(config.WEATHER_DAILY_VARS) - set(weather.columns)
    if missing_cols:
        raise ValueError(f"Weather archive is missing columns: {sorted(missing_cols)}")
    return weather[["ds", *config.WEATHER_DAILY_VARS]]


def load_weather_forecast() -> pd.DataFrame:
    """Load the 14-day weather forecast as future regressor values.

    Returns:
        DataFrame with datetime column ``ds`` and the ``REGRESSORS`` columns.

    Raises:
        FileNotFoundError: If the forecast CSV has not been downloaded.
        ValueError: If a configured regressor is absent or missing values.
    """
    path = config.WEATHER_FORECAST_CSV
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run 'python -m src.download' first.")
    forecast = pd.read_csv(path, parse_dates=["date"]).rename(columns={"date": "ds"})
    missing_cols = set(config.REGRESSORS) - set(forecast.columns)
    if missing_cols:
        raise ValueError(f"Weather forecast is missing columns: {sorted(missing_cols)}")
    forecast = forecast[["ds", *config.REGRESSORS]]
    if forecast[config.REGRESSORS].isna().any().any():
        raise ValueError("Weather forecast contains missing regressor values")
    return forecast


def build_model_frame(daily: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Left-join weather onto the daily demand series and validate regressors.

    Isolated regressor gaps (up to ``MAX_INTERPOLATED_GAP_DAYS`` days) are
    linearly interpolated and logged. Trailing rows that still lack a
    regressor (the weather archive lags real time by a few days) are dropped
    with a warning rather than silently imputed. Any remaining interior gap
    raises, because a model frame with holes is not fit for training.

    Args:
        daily: Frame with columns ``ds`` and ``y``.
        weather: Frame with column ``ds`` and the daily weather variables.

    Returns:
        Frame with columns ``ds``, ``y`` and every ``REGRESSORS`` column,
        persisted to ``data/processed/model_frame.parquet``.

    Raises:
        ValueError: If regressor values are missing on interior rows after
            interpolation.
    """
    frame = daily.merge(weather[["ds", *config.REGRESSORS]], on="ds", how="left")
    for reg in config.REGRESSORS:
        n_missing = int(frame[reg].isna().sum())
        if n_missing:
            logger.warning(
                "Regressor %s missing on %d rows, interpolating short gaps", reg, n_missing
            )
            frame[reg] = frame[reg].interpolate(
                limit=MAX_INTERPOLATED_GAP_DAYS, limit_area="inside"
            )
    incomplete = frame[config.REGRESSORS].isna().any(axis=1)
    if incomplete.any():
        tail_start = (~incomplete).cumsum().max()
        trailing = incomplete & ((~incomplete).cumsum() == tail_start)
        if trailing.any():
            logger.warning(
                "Dropping %d trailing rows without weather (archive lags a few days): %s..%s",
                int(trailing.sum()),
                frame.loc[trailing, "ds"].min().date(),
                frame.loc[trailing, "ds"].max().date(),
            )
            frame = frame[~trailing]
        interior = frame[config.REGRESSORS].isna().any(axis=1)
        if interior.any():
            raise ValueError(
                f"Regressors still missing on {int(interior.sum())} interior rows: "
                f"{frame.loc[interior, 'ds'].dt.date.tolist()[:10]}"
            )
    frame = frame.reset_index(drop=True)
    frame.to_parquet(config.MODEL_FRAME_PATH, index=False)
    logger.info(
        "Model frame: %d rows, %s to %s, regressors %s",
        len(frame),
        frame["ds"].min().date(),
        frame["ds"].max().date(),
        config.REGRESSORS,
    )
    return frame
