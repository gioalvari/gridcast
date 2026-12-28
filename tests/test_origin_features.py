from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast.columns import Col
from gridcast.data import generate_synthetic_load
from gridcast.features import build_forecast_features
from gridcast.origin_features import (
    ORIGIN_FEATURE_COLUMNS,
    OriginFeature,
    build_origin_features,
    training_origins,
)
from gridcast.origin_study import (
    ABSOLUTE_ERROR,
    CONFIRMATION_CONFIG,
    DAILY_NAIVE,
    DELAYED_EXOGENOUS,
    DELAYED_LOAD,
    DIFFERENCE_EXOGENOUS,
    DIFFERENCE_LOAD,
    ORIGIN_EXOGENOUS,
    ORIGIN_LOAD,
    OriginStudyConfig,
    run_origin_study,
    write_origin_study,
)

ORIGIN = 24 * 30


def _inputs() -> tuple[pd.DataFrame, pd.Series]:
    data = generate_synthetic_load(periods=24 * 40)
    return build_forecast_features(data), data[Col.TARGET].astype(float)


def test_origin_features_ignore_load_from_the_forecast_period() -> None:
    data = generate_synthetic_load(periods=24 * 40)
    changed = data.copy()
    changed.loc[ORIGIN:, Col.TARGET] *= 3

    before, _ = build_origin_features(
        build_forecast_features(data), data[Col.TARGET], [ORIGIN]
    )
    after, _ = build_origin_features(
        build_forecast_features(changed), changed[Col.TARGET], [ORIGIN]
    )

    pd.testing.assert_frame_equal(before, after)
    assert before.notna().all().all()


def test_origin_features_use_the_latest_observed_day() -> None:
    features, target = _inputs()

    rows, positions = build_origin_features(features, target, [ORIGIN, ORIGIN + 24])

    first = rows.iloc[:168]
    last_day = target.iloc[ORIGIN - 24 : ORIGIN].to_numpy()
    assert list(rows.columns) == [*features.columns, *ORIGIN_FEATURE_COLUMNS]
    np.testing.assert_array_equal(positions[:168], np.arange(ORIGIN, ORIGIN + 168))
    np.testing.assert_allclose(
        first[OriginFeature.SAME_HOUR_LAST_DAY], np.tile(last_day, 7)
    )
    np.testing.assert_allclose(first[OriginFeature.MEAN_LAST_DAY], last_day.mean())
    np.testing.assert_allclose(
        first[OriginFeature.LAST_DAY_CHANGE],
        last_day.mean() - target.iloc[ORIGIN - 192 : ORIGIN - 168].mean(),
    )
    assert first[OriginFeature.HORIZON_HOUR].tolist() == list(range(1, 169))


def test_training_origins_never_reach_the_forecast_origin() -> None:
    origins = training_origins(2_000, 1_000, 168, 48)

    assert origins == sorted(origins)
    assert max(origins) + 168 == 2_000
    assert min(origins) >= 1_000
    with pytest.raises(ValueError, match="positive"):
        training_origins(2_000, 1_000, 168, 0)


@pytest.mark.parametrize(
    ("origins", "horizon", "message"),
    [
        ([], 168, "non-empty"),
        ([10], 168, "warmup"),
        ([24 * 39], 168, "warmup"),
        ([ORIGIN], 169, "between 1 and 168"),
    ],
)
def test_origin_features_reject_invalid_requests(
    origins: list[int], horizon: int, message: str
) -> None:
    features, target = _inputs()
    with pytest.raises(ValueError, match=message):
        build_origin_features(features, target, origins, horizon)
    with pytest.raises(ValueError, match="equal lengths"):
        build_origin_features(features.iloc[1:], target, [ORIGIN])


def test_origin_study_excludes_the_holdout(tmp_path: Path) -> None:
    periods = 24 * 366 + 24 * 7 * 12
    data = generate_synthetic_load(periods=periods)
    weather = pd.DataFrame(
        {
            Col.TIMESTAMP: data[Col.TIMESTAMP],
            Col.TEMPERATURE: 12 + 10 * np.sin(np.arange(periods) * 2 * np.pi / 24),
        }
    )
    config = OriginStudyConfig(
        validation_folds=2, holdout_folds=1, n_estimators=3, replicates=50
    )
    changed = data.copy()
    changed.loc[periods - 168 :, Col.TARGET] *= 3

    forecasts = run_origin_study(data, weather, config)
    summary = write_origin_study(forecasts, config, tmp_path)

    pd.testing.assert_frame_equal(forecasts, run_origin_study(changed, weather, config))
    assert forecasts[Col.TIMESTAMP].max() < data[Col.TIMESTAMP].iloc[-168]
    assert forecasts[ABSOLUTE_ERROR].notna().all()
    assert summary["folds"] == 2
    assert set(forecasts[Col.MODEL]) == {
        DAILY_NAIVE,
        DELAYED_LOAD,
        DELAYED_EXOGENOUS,
        ORIGIN_LOAD,
        ORIGIN_EXOGENOUS,
        DIFFERENCE_LOAD,
        DIFFERENCE_EXOGENOUS,
    }
    assert (tmp_path / "summary.json").exists()
    with pytest.raises(ValueError, match="insufficient history"):
        run_origin_study(data.iloc[:9_000], weather, config)
    with pytest.raises(ValueError, match="positive"):
        OriginStudyConfig(validation_folds=0)


def test_confirmation_folds_rotate_the_start_weekday(tmp_path: Path) -> None:
    periods = 24 * 366 + 24 * 7 * 14
    data = generate_synthetic_load(periods=periods)
    weather = pd.DataFrame(
        {Col.TIMESTAMP: data[Col.TIMESTAMP], Col.TEMPERATURE: np.full(periods, 15.0)}
    )
    config = OriginStudyConfig(
        validation_folds=7,
        holdout_folds=1,
        fold_step_hours=192,
        n_estimators=2,
        replicates=50,
    )

    forecasts = run_origin_study(data, weather, config)
    summary = write_origin_study(forecasts, config, tmp_path)

    starts = summary["folds_by_start_weekday"]
    assert isinstance(starts, dict)
    assert len(starts) == 7 and set(starts.values()) == {1}
    assert not forecasts.duplicated([Col.MODEL, Col.TIMESTAMP]).any()
    assert "comparisons" not in summary
    comparisons = summary["confirmation_comparisons"]
    assert isinstance(comparisons, list) and len(comparisons) == 3
    assert CONFIRMATION_CONFIG.validation_folds % 7 == 0
    with pytest.raises(ValueError, match="overlap"):
        OriginStudyConfig(fold_step_hours=24)
