"""Direct multi-horizon features anchored to each forecast origin."""

from collections.abc import Sequence
from enum import StrEnum

import numpy as np
import pandas as pd
from numpy.typing import NDArray

DAY_HOURS = 24
WEEK_HOURS = 24 * 7
ORIGIN_WARMUP_HOURS = 2 * WEEK_HOURS


class OriginFeature(StrEnum):
    """Features that read only load observed before the forecast origin."""

    HORIZON_HOUR = "horizon_hour"
    SAME_HOUR_LAST_DAY = "same_hour_last_observed_day"
    MEAN_LAST_DAY = "mean_24h_before_origin"
    MEAN_LAST_WEEK = "mean_168h_before_origin"
    LAST_DAY_CHANGE = "last_day_change_from_previous_week"


ORIGIN_FEATURE_COLUMNS = [feature.value for feature in OriginFeature]


def build_origin_features(
    features: pd.DataFrame,
    target: pd.Series,
    origins: Sequence[int],
    horizon: int = WEEK_HOURS,
) -> tuple[pd.DataFrame, NDArray[np.intp]]:
    """Build one feature row per forecast origin and horizon hour.

    Delayed features ignore the most recent week for the first horizon hours.
    These features add the load level known at the origin, so a target row can
    appear once per origin with different information.

    Parameters
    ----------
    features : pandas.DataFrame
        Leakage-safe features aligned with ``target``. Every column must already
        be known at the start of a ``horizon``-hour forecast.
    target : pandas.Series
        Regular hourly load.
    origins : sequence of int
        Positions of the first forecast hour. Load at or after an origin is never
        read for the rows of that origin.
    horizon : int, default=168
        Hours forecast from each origin.

    Returns
    -------
    tuple
        Feature rows and the position in ``target`` that each row predicts.
    """
    if len(features) != len(target):
        raise ValueError("features and target must have equal lengths")
    if not 1 <= horizon <= WEEK_HOURS:
        raise ValueError("horizon must be between 1 and 168")
    starts = np.asarray(origins, dtype=np.intp)
    if starts.ndim != 1 or starts.size == 0:
        raise ValueError("origins must be a non-empty one-dimensional sequence")
    if starts.min() < ORIGIN_WARMUP_HOURS or starts.max() + horizon > len(target):
        raise ValueError("origins must leave room for warmup history and the horizon")

    load = target.to_numpy(dtype=np.float64)
    last_day = target.rolling(DAY_HOURS).mean().to_numpy(dtype=np.float64)
    last_week = target.rolling(WEEK_HOURS).mean().to_numpy(dtype=np.float64)
    steps = np.arange(horizon)
    positions = (starts[:, None] + steps).ravel()
    known = np.repeat(starts - 1, horizon)
    days_ahead = np.tile(steps // DAY_HOURS + 1, len(starts))

    rows = features.iloc[positions].reset_index(drop=True)
    rows[OriginFeature.HORIZON_HOUR.value] = np.tile(steps + 1.0, len(starts))
    rows[OriginFeature.SAME_HOUR_LAST_DAY.value] = load[
        positions - DAY_HOURS * days_ahead
    ]
    rows[OriginFeature.MEAN_LAST_DAY.value] = last_day[known]
    rows[OriginFeature.MEAN_LAST_WEEK.value] = last_week[known]
    rows[OriginFeature.LAST_DAY_CHANGE.value] = (
        last_day[known] - last_day[known - WEEK_HOURS]
    )
    return rows, positions


def training_origins(
    forecast_origin: int, max_train_hours: int, horizon: int, step: int
) -> list[int]:
    """Return past origins whose whole horizon ends before ``forecast_origin``."""
    if min(forecast_origin, max_train_hours, horizon, step) < 1:
        raise ValueError("origin, history, horizon, and step must be positive")
    first = max(ORIGIN_WARMUP_HOURS, forecast_origin - max_train_hours)
    return list(range(forecast_origin - horizon, first - 1, -step))[::-1]
