"""Evaluation: seasonal-naive baseline, error metrics, and rolling cross-validation."""

import logging

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

from src import config

logger = logging.getLogger(__name__)

SEASONAL_LAG_DAYS = 7


def seasonal_naive_forecast(history: pd.DataFrame, horizon_index: pd.DatetimeIndex) -> pd.Series:
    """Predict each future day as the observed value seven days earlier.

    For horizons longer than one week the lag is folded back into the history
    (day t is predicted from the most recent observed day sharing its weekday),
    so the baseline never peeks at the window it is predicting.

    Args:
        history: Observed data with columns ``ds`` and ``y``, all strictly
            before the horizon.
        horizon_index: The future dates to predict.

    Returns:
        Series of predictions indexed by ``horizon_index``.

    Raises:
        ValueError: If history overlaps the horizon or is too short.
    """
    hist = history.set_index("ds")["y"].sort_index()
    if hist.index.max() >= horizon_index.min():
        raise ValueError("History overlaps the forecast horizon, refusing to leak")
    if len(hist) < SEASONAL_LAG_DAYS:
        raise ValueError(f"Need at least {SEASONAL_LAG_DAYS} days of history")
    predictions = []
    for day in horizon_index:
        lookback = day - pd.Timedelta(days=SEASONAL_LAG_DAYS)
        while lookback not in hist.index or pd.isna(hist.get(lookback)):
            lookback -= pd.Timedelta(days=SEASONAL_LAG_DAYS)
            if lookback < hist.index.min():
                raise ValueError(f"No weekly-lagged observation available for {day.date()}")
        predictions.append(hist[lookback])
    return pd.Series(predictions, index=horizon_index, name="yhat_naive")


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, and MAPE for a forecast.

    MAPE is computed only over rows where the actual is nonzero, so a
    zero-demand day cannot divide by zero.

    Args:
        y_true: Observed values.
        y_pred: Predicted values, aligned with ``y_true``.

    Returns:
        Dict with keys ``MAE``, ``RMSE``, ``MAPE`` (MAPE in percent).

    Raises:
        ValueError: If the inputs differ in length or are empty.
    """
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError(f"Length mismatch: {true.shape} vs {pred.shape}")
    if true.size == 0:
        raise ValueError("Empty inputs")
    errors = true - pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    nonzero = true != 0
    if not nonzero.any():
        mape = float("nan")
        logger.warning("All actuals are zero, MAPE undefined")
    else:
        mape = float(np.mean(np.abs(errors[nonzero] / true[nonzero])) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def run_cross_validation(model: Prophet, df: pd.DataFrame) -> pd.DataFrame:
    """Run Prophet rolling-origin cross-validation and summarize performance.

    Uses the windows configured in ``src.config`` (initial two years, step 90
    days, horizon 30 days). Weather regressors are historical actuals here,
    which is correct for backtesting because past weather is known.

    Args:
        model: A fitted Prophet model.
        df: The full history the model was evaluated against (unused directly,
            Prophet re-slices its own stored history, kept for signature
            clarity and future checks).

    Returns:
        The ``performance_metrics`` summary frame (one row per horizon step).
    """
    cv_results = cross_validation(
        model,
        initial=config.CV_INITIAL,
        period=config.CV_PERIOD,
        horizon=config.CV_HORIZON,
    )
    summary = performance_metrics(cv_results)
    logger.info("Cross-validation produced %d forecast points", len(cv_results))
    return summary
