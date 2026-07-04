"""Prophet model construction, fitting, and (de)serialization."""

import logging
from pathlib import Path

import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

from src import config

logger = logging.getLogger(__name__)


def build_model() -> Prophet:
    """Construct the Prophet model used throughout the project.

    Yearly and weekly seasonality are on, daily is off because the series is
    already aggregated to days. US public holidays enter via Prophet's
    built-in holiday table. Each configured weather variable is attached as
    an external regressor.

    Returns:
        An unfitted, fully configured Prophet instance.
    """
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="additive",
        interval_width=0.9,
    )
    model.add_country_holidays(country_name="US")
    for regressor in config.REGRESSORS:
        model.add_regressor(regressor)
    return model


def fit_model(model: Prophet, train_df: pd.DataFrame) -> Prophet:
    """Fit a Prophet model on the training frame.

    Args:
        model: Unfitted Prophet instance from :func:`build_model`.
        train_df: Frame with ``ds``, ``y`` and every regressor column.

    Returns:
        The fitted model (same object, returned for chaining).

    Raises:
        ValueError: If a configured regressor column is absent.
    """
    missing = [r for r in config.REGRESSORS if r not in train_df.columns]
    if missing:
        raise ValueError(f"Training frame lacks regressor columns: {missing}")
    logger.info(
        "Fitting Prophet on %d rows (%s to %s)",
        len(train_df),
        train_df["ds"].min().date(),
        train_df["ds"].max().date(),
    )
    return model.fit(train_df)


def save_model(model: Prophet, path: Path) -> None:
    """Serialize a fitted Prophet model to JSON.

    Args:
        model: Fitted Prophet instance.
        path: Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model_to_json(model), encoding="utf-8")
    logger.info("Model saved to %s", path)


def load_model(path: Path) -> Prophet:
    """Load a serialized Prophet model from JSON.

    Args:
        path: File written by :func:`save_model`.

    Returns:
        The deserialized Prophet model.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"No serialized model at {path}")
    return model_from_json(path.read_text(encoding="utf-8"))
