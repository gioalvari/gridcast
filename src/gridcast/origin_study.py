"""Validation-only study of forecast-origin features for LightGBM."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gridcast.baselines import SeasonalNaiveForecaster
from gridcast.columns import Col
from gridcast.features import (
    BASE_FEATURE_COLUMNS,
    EXOGENOUS_WARMUP_HOURS,
    build_exogenous_features,
)
from gridcast.model_comparison import circular_block_indices
from gridcast.models import LightGBMLoadForecaster
from gridcast.origin_features import (
    DAY_HOURS,
    WEEK_HOURS,
    OriginFeature,
    build_origin_features,
    training_origins,
)

DAILY_NAIVE = "seasonal_naive_24h"
DELAYED_LOAD = "lightgbm"
DELAYED_EXOGENOUS = "lightgbm_exogenous"
ORIGIN_LOAD = "lightgbm_origin"
ORIGIN_EXOGENOUS = "lightgbm_origin_exogenous"
DIFFERENCE_LOAD = "lightgbm_origin_difference"
DIFFERENCE_EXOGENOUS = "lightgbm_origin_difference_exogenous"
COMPARISONS = ((ORIGIN_LOAD, DELAYED_LOAD), (ORIGIN_EXOGENOUS, DELAYED_EXOGENOUS))
# Planned after the first family was known, so it is adjusted and reported apart.
DIFFERENCE_COMPARISONS = (
    (DIFFERENCE_LOAD, ORIGIN_LOAD),
    (DIFFERENCE_EXOGENOUS, ORIGIN_EXOGENOUS),
)
DIFFERENCE_FIRST_DAY = "lightgbm_origin_difference_first_day"
# Fixed before running the confirmation period.
CONFIRMATION_COMPARISONS = (
    *COMPARISONS,
    (DIFFERENCE_FIRST_DAY, ORIGIN_LOAD),
)
HORIZON_DAY = "horizon_day"
ABSOLUTE_ERROR = "absolute_error"


@dataclass(frozen=True)
class OriginStudyConfig:
    """Fixed design of the origin-feature study.

    Parameters
    ----------
    validation_folds : int, default=52
        Weekly folds that end where the historical holdout starts.
    holdout_folds : int, default=52
        Trailing weekly folds excluded from the study.
    fold_step_hours : int, default=168
        Distance between evaluated origins. A step of 192 hours starts each fold
        one weekday later than the previous one, without overlapping horizons.
    max_train_hours : int, default=43800
        Most recent history available to each fold.
    origin_step_hours : int, default=48
        Distance between training origins. A multiple of 24 keeps every training
        origin at the same hour of day as the evaluated origin.
    n_estimators : int, default=300
        LightGBM boosting iterations.
    block_length : int, default=4
        Weeks in each circular bootstrap block.
    replicates : int, default=100000
        Bootstrap resamples.
    seed : int, default=20261228
        Bootstrap seed.
    """

    validation_folds: int = 52
    holdout_folds: int = 52
    fold_step_hours: int = WEEK_HOURS
    max_train_hours: int = 24 * 365 * 5
    origin_step_hours: int = 48
    n_estimators: int = 300
    block_length: int = 4
    replicates: int = 100_000
    seed: int = 20_261_228

    def __post_init__(self) -> None:
        """Validate the study size."""
        if min(asdict(self).values()) < 1:
            raise ValueError("origin study settings must be positive")
        if self.fold_step_hours < WEEK_HOURS:
            raise ValueError("evaluated horizons must not overlap")

    @property
    def rotates_start_day(self) -> bool:
        """Return whether folds start on different weekdays."""
        return self.fold_step_hours % WEEK_HOURS != 0


# The two years before the first study: 91 folds, 13 for each start weekday. The
# excluded weeks are the first study year and the historical holdout.
CONFIRMATION_CONFIG = OriginStudyConfig(
    validation_folds=91, holdout_folds=104, fold_step_hours=WEEK_HOURS + DAY_HOURS
)


def run_origin_study(
    data: pd.DataFrame, weather: pd.DataFrame, config: OriginStudyConfig | None = None
) -> pd.DataFrame:
    """Forecast every validation fold without reading the historical holdout.

    Returns
    -------
    pandas.DataFrame
        One row per model, fold, and forecast hour.
    """
    config = config or OriginStudyConfig()
    study_end = len(data) - config.holdout_folds * WEEK_HOURS
    first = study_end - config.validation_folds * config.fold_step_hours
    if first <= EXOGENOUS_WARMUP_HOURS + WEEK_HOURS:
        raise ValueError("insufficient history before the validation folds")
    # Drop the holdout before building features so that it cannot be used.
    data = data.iloc[:study_end].reset_index(drop=True)
    exogenous = build_exogenous_features(data, weather)
    feature_sets = {
        (DELAYED_LOAD, ORIGIN_LOAD, DIFFERENCE_LOAD): exogenous[BASE_FEATURE_COLUMNS],
        (DELAYED_EXOGENOUS, ORIGIN_EXOGENOUS, DIFFERENCE_EXOGENOUS): exogenous,
    }
    target = data[Col.TARGET].astype(float)
    frames = []
    for fold, origin in enumerate(
        range(first, study_end, config.fold_step_hours), start=1
    ):
        end = origin + WEEK_HOURS
        train_start = max(0, origin - config.max_train_hours)
        history = cast(
            NDArray[np.float64], target.iloc[:origin].to_numpy(dtype=np.float64)
        )
        predictions = {
            DAILY_NAIVE: SeasonalNaiveForecaster(DAY_HOURS)
            .fit(history)
            .predict(WEEK_HOURS)
        }
        past_origins = training_origins(
            origin, config.max_train_hours, WEEK_HOURS, config.origin_step_hours
        )
        for names, features in feature_sets.items():
            delayed_name, origin_name, difference_name = names
            predictions[delayed_name] = (
                LightGBMLoadForecaster(n_estimators=config.n_estimators)
                .fit(features.iloc[train_start:origin], target.iloc[train_start:origin])
                .predict(features.iloc[origin:end])
            )
            train_rows, positions = build_origin_features(
                features, target, past_origins
            )
            forecast_rows, _ = build_origin_features(features, target, [origin])
            train_target = target.iloc[positions].reset_index(drop=True)
            predictions[origin_name] = (
                LightGBMLoadForecaster(n_estimators=config.n_estimators)
                .fit(train_rows, train_target)
                .predict(forecast_rows)
            )
            last_day = OriginFeature.SAME_HOUR_LAST_DAY.value
            predictions[difference_name] = forecast_rows[last_day].to_numpy(
                dtype=np.float64
            ) + (
                LightGBMLoadForecaster(n_estimators=config.n_estimators)
                .fit(train_rows, train_target - train_rows[last_day])
                .predict(forecast_rows)
            )
        if config.rotates_start_day:
            predictions[DIFFERENCE_FIRST_DAY] = np.concatenate(
                [
                    predictions[DIFFERENCE_LOAD][:DAY_HOURS],
                    predictions[ORIGIN_LOAD][DAY_HOURS:],
                ]
            )
        actual = target.iloc[origin:end].to_numpy(dtype=np.float64)
        for model, prediction in predictions.items():
            frames.append(
                pd.DataFrame(
                    {
                        Col.TIMESTAMP: data[Col.TIMESTAMP].iloc[origin:end].to_numpy(),
                        Col.MODEL: model,
                        Col.FOLD: fold,
                        HORIZON_DAY: np.arange(WEEK_HOURS) // DAY_HOURS + 1,
                        Col.TARGET: actual,
                        Col.PREDICTION: prediction,
                        ABSOLUTE_ERROR: np.abs(actual - prediction),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _paired_comparisons(
    weekly: pd.DataFrame,
    indices: NDArray[np.int64],
    family: tuple[tuple[str, str], ...],
) -> list[dict[str, object]]:
    """Compare weekly errors with Bonferroni adjustment inside one family."""
    tail = 0.05 / len(family) / 2
    comparisons: list[dict[str, object]] = []
    for candidate, reference in family:
        gain = (weekly[reference] - weekly[candidate]).to_numpy(dtype=np.float64)
        lower, upper = np.quantile(gain[indices].mean(axis=1), [tail, 1 - tail])
        comparisons.append(
            {
                "candidate": candidate,
                "reference": reference,
                "improvement_mw": float(gain.mean()),
                "improvement_percent": float(
                    100 * gain.mean() / weekly[reference].mean()
                ),
                "adjusted_interval_mw": [float(lower), float(upper)],
                "weekly_wins": int((gain > 0).sum()),
            }
        )
    return comparisons


def summarize_origin_study(
    forecasts: pd.DataFrame, config: OriginStudyConfig
) -> dict[str, object]:
    """Aggregate errors and compare each pair with a circular block bootstrap."""
    by_day = forecasts.pivot_table(
        index=Col.MODEL, columns=HORIZON_DAY, values=ABSOLUTE_ERROR
    )
    weekly = forecasts.pivot_table(
        index=Col.FOLD, columns=Col.MODEL, values=ABSOLUTE_ERROR
    )
    indices = circular_block_indices(
        len(weekly),
        min(config.block_length, len(weekly)),
        config.replicates,
        np.random.Generator(np.random.PCG64(config.seed)),
    )
    comparisons: dict[str, object]
    if config.rotates_start_day:
        starts = forecasts.groupby(Col.FOLD)[Col.TIMESTAMP].min().dt.day_name()
        first_day = forecasts.loc[forecasts[HORIZON_DAY] == 1]
        by_start = first_day.pivot_table(
            index=first_day[Col.FOLD].map(starts),
            columns=Col.MODEL,
            values=ABSOLUTE_ERROR,
        )
        comparisons = {
            "folds_by_start_weekday": {
                str(name): int(count) for name, count in starts.value_counts().items()
            },
            "first_day_mae_by_start_weekday_mw": {
                str(name): {str(model): float(row[model]) for model in by_start.columns}
                for name, row in by_start.iterrows()
            },
            "confirmation_comparisons": _paired_comparisons(
                weekly, indices, CONFIRMATION_COMPARISONS
            ),
        }
    else:
        comparisons = {
            "comparisons": _paired_comparisons(weekly, indices, COMPARISONS),
            "difference_comparisons": _paired_comparisons(
                weekly, indices, DIFFERENCE_COMPARISONS
            ),
        }
    return {
        "config": asdict(config),
        "folds": len(weekly),
        "start": str(forecasts[Col.TIMESTAMP].min()),
        "end": str(forecasts[Col.TIMESTAMP].max()),
        "mae_mw": {str(name): float(value) for name, value in weekly.mean().items()},
        "mae_by_horizon_day_mw": {
            str(name): [float(value) for value in row]
            for name, row in by_day.iterrows()
        },
        **comparisons,
    }


def write_origin_study(
    forecasts: pd.DataFrame, config: OriginStudyConfig, output_dir: Path
) -> dict[str, object]:
    """Write forecasts and the summary, then return the summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_origin_study(forecasts, config)
    forecasts.to_parquet(output_dir / "forecasts.parquet", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
