import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gridcast.columns import Col
from gridcast.data import generate_synthetic_load
from gridcast.features import BASE_FEATURE_COLUMNS, build_forecast_features
from gridcast.origin_features import build_origin_features
from gridcast.serving.bundle import (
    CALIBRATION_ORIGIN_STEP_HOURS,
    MIN_HISTORY_HOURS,
    TRAINING_ORIGIN_STEP_HOURS,
    BundleIntegrityError,
    DriftReference,
    ModelManifest,
    _validation_summary,
    load_bundle,
    train_bundle,
    write_bundle,
)
from gridcast.serving.predictor import (
    InvalidHistoryError,
    Predictor,
    fallback_forecast,
    population_stability_index,
    validate_history,
)


@pytest.mark.parametrize(
    "edges, proportions",
    [
        ([0.0], []),
        ([0.0, 1.0], [0.4]),
        ([0.0, float("inf")], [1.0]),
        ([1.0, 0.0], [1.0]),
    ],
)
def test_drift_reference_validation(
    edges: list[float], proportions: list[float]
) -> None:
    with pytest.raises(ValidationError):
        DriftReference(feature="lag", bin_edges=edges, proportions=proportions)


def test_bundle_failure_paths(bundle_directory: Path, tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        write_bundle(
            train_bundle(
                generate_synthetic_load(periods=1681),
                "1.0.0",
                n_estimators=1,
                calibration_hours=168,
            ),
            bundle_directory,
        )
    with pytest.raises(BundleIntegrityError, match="does not exist"):
        load_bundle(tmp_path / "missing")
    unexpected = tmp_path / "unexpected"
    shutil.copytree(bundle_directory, unexpected)
    (unexpected / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="missing or unexpected"):
        load_bundle(unexpected)
    invalid = tmp_path / "invalid"
    shutil.copytree(bundle_directory, invalid)
    manifest = json.loads((invalid / "manifest.json").read_text())
    manifest["bundle_format"] = 2
    (invalid / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="unsupported bundle format"):
        load_bundle(invalid)
    manifest = load_bundle(bundle_directory).manifest.model_dump()
    manifest["feature_columns"] = ["wrong"]
    with pytest.raises(ValidationError, match="feature_columns"):
        ModelManifest.model_validate(manifest)
    for field, value, message in (
        ("model_name", "wrong", "model_name"),
        ("quantiles", [0.1], "quantiles"),
        ("calendar_timezone", "Mars/Base", "unknown timezone"),
        ("files", {"point.txt": "0" * 64}, "files"),
        ("files", dict.fromkeys(manifest["files"], "bad"), "hashes"),
    ):
        invalid_manifest = load_bundle(bundle_directory).manifest.model_dump()
        invalid_manifest[field] = value
        with pytest.raises(ValidationError, match=message):
            ModelManifest.model_validate(invalid_manifest)
    with pytest.raises(ValueError, match="insufficient"):
        train_bundle(
            generate_synthetic_load(periods=500),
            "1.0.0",
            n_estimators=1,
            calibration_hours=168,
        )
    with pytest.raises(ValueError, match="positive"):
        train_bundle(generate_synthetic_load(periods=1681), "1.0.0", n_estimators=0)
    corrupt_model = tmp_path / "corrupt-model"
    shutil.copytree(bundle_directory, corrupt_model)
    manifest = json.loads((corrupt_model / "manifest.json").read_text())
    (corrupt_model / "point.txt").write_text("not a booster", encoding="utf-8")
    from gridcast.provenance import file_sha256

    manifest["files"]["point.txt"] = file_sha256(corrupt_model / "point.txt")
    (corrupt_model / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="could not load native model"):
        load_bundle(corrupt_model)


def test_predictor_and_fallback_error_paths(bundle_directory: Path) -> None:
    predictor = Predictor(load_bundle(bundle_directory))
    history = generate_synthetic_load(periods=336)
    with pytest.raises(ValueError, match="horizon_hours"):
        predictor.predict(history, 0)
    with pytest.raises(ValueError, match="at least"):
        predictor.predict(history.iloc[:10], 1)
    irregular = history.copy()
    irregular.loc[1, Col.TIMESTAMP] += pd.Timedelta(minutes=30)
    with pytest.raises(ValueError, match="regular hourly"):
        predictor.predict(irregular, 1)
    with pytest.raises(ValueError, match="horizon_hours"):
        fallback_forecast(history, 169, "0.1.0", "test")
    with pytest.raises(ValueError, match="values"):
        population_stability_index(np.array([]), [0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="reference"):
        population_stability_index(np.array([1.0]), [0.0, 1.0], [0.5])


def test_validate_history_raises_dedicated_client_error() -> None:
    history = generate_synthetic_load(periods=336)
    history.loc[1, Col.TIMESTAMP] += pd.Timedelta(minutes=30)
    with pytest.raises(InvalidHistoryError, match="regular hourly"):
        validate_history(history, 336)


def test_training_requires_a_calendar_for_naive_timestamps() -> None:
    data = generate_synthetic_load(periods=1681)
    data[Col.TIMESTAMP] = data[Col.TIMESTAMP].dt.tz_localize(None)

    with pytest.raises(ValueError, match="timezone is required"):
        train_bundle(data, "1.0.0", n_estimators=1, calibration_hours=168)


def test_predictions_do_not_depend_on_the_request_timezone(tmp_path: Path) -> None:
    data = generate_synthetic_load(periods=1681)
    local = data.copy()
    local[Col.TIMESTAMP] = local[Col.TIMESTAMP].dt.tz_localize(None)
    trained = train_bundle(
        local,
        "1.0.0",
        timezone="Etc/GMT+5",
        n_estimators=20,
        calibration_hours=168,
    )
    predictor = Predictor(load_bundle(write_bundle(trained, tmp_path / "bundle")))
    history = local.iloc[-336:].reset_index(drop=True)
    history[Col.TIMESTAMP] = history[Col.TIMESTAMP].dt.tz_localize("Etc/GMT+5")
    in_utc = history.assign(
        **{Col.TIMESTAMP: history[Col.TIMESTAMP].dt.tz_convert("UTC")}
    )

    from_local = predictor.predict(history, 24)
    from_utc = predictor.predict(in_utc, 24)

    assert trained.manifest.calendar_timezone == "Etc/GMT+5"
    np.testing.assert_array_equal(from_local.point, from_utc.point)
    np.testing.assert_array_equal(from_local.p10, from_utc.p10)
    assert (from_local.timestamps == from_utc.timestamps).all()
    assert str(from_utc.timestamps.dt.tz) == "UTC"
    naive = history.assign(
        **{Col.TIMESTAMP: history[Col.TIMESTAMP].dt.tz_localize(None)}
    )
    with pytest.raises(InvalidHistoryError, match="timezone-aware"):
        predictor.predict(naive, 24)


def test_reported_coverage_excludes_the_evaluated_block() -> None:
    forecasts = pd.DataFrame(
        {
            "block": np.repeat([0, 1, 2, 3], 10),
            "actual": np.repeat([100.0, 100.0, 100.0, 200.0], 10),
            "point": 100.0,
            "p10": 90.0,
            "p90": 110.0,
        }
    )

    summary = _validation_summary(forecasts, 40, 10)

    assert summary.evaluation_hours == 20
    assert summary.calibrated_interval_coverage == 0.5
    assert summary.point_mae_mw == 50.0


def test_calibration_and_serving_build_the_same_forecast(tmp_path: Path) -> None:
    data = generate_synthetic_load(periods=1681)
    trained = train_bundle(data, "1.0.0", n_estimators=5, calibration_hours=168)
    bundle = load_bundle(write_bundle(trained, tmp_path / "parity"))
    origin = 1400
    base = build_forecast_features(data)[BASE_FEATURE_COLUMNS]
    offline, _ = build_origin_features(base, data[Col.TARGET], [origin], 168)

    # The minimum history a client may send must reproduce the training features.
    served = Predictor(bundle).predict(
        data.iloc[origin - MIN_HISTORY_HOURS : origin].reset_index(drop=True), 168
    )

    np.testing.assert_allclose(served.point, bundle.point.predict(offline))


def test_recent_load_changes_the_forecast(tmp_path: Path) -> None:
    data = generate_synthetic_load(periods=1681)
    # Daily level changes persist, so only recent load can explain them.
    steps = np.random.default_rng(42).normal(0, 0.05, len(data) // 24 + 1)
    data[Col.TARGET] *= np.exp(np.repeat(np.cumsum(steps), 24)[: len(data)])
    trained = train_bundle(data, "1.0.0", n_estimators=50, calibration_hours=168)
    predictor = Predictor(load_bundle(write_bundle(trained, tmp_path / "recent")))
    history = data.iloc[-336:].reset_index(drop=True)
    changed = history.copy()
    changed.loc[changed.index[-24:], Col.TARGET] *= 1.3

    baseline = predictor.predict(history, 24).point
    updated = predictor.predict(changed, 24).point

    assert not np.allclose(updated, baseline)


def test_origin_steps_cover_every_hour_of_the_week() -> None:
    for step in (TRAINING_ORIGIN_STEP_HOURS, CALIBRATION_ORIGIN_STEP_HOURS):
        assert len({index * step % 168 for index in range(168)}) == 168
