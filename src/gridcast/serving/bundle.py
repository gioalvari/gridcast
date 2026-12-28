"""Versioned, integrity-checked native LightGBM model bundles."""

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import lightgbm
import numpy as np
import pandas as pd
from lightgbm import Booster
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import gridcast
from gridcast.columns import Col
from gridcast.features import BASE_FEATURE_COLUMNS, build_forecast_features
from gridcast.metrics import interval_coverage, mean_absolute_error
from gridcast.models import LightGBMLoadForecaster, LightGBMQuantileForecaster
from gridcast.origin_features import (
    ORIGIN_FEATURE_COLUMNS,
    ORIGIN_WARMUP_HOURS,
    build_origin_features,
    training_origins,
)
from gridcast.pjm import validate_hourly_load
from gridcast.probabilistic import (
    LOWER_QUANTILE,
    MEDIAN_QUANTILE,
    UPPER_QUANTILE,
    conformal_correction,
)
from gridcast.provenance import dataframe_sha256, file_sha256

# Format 3 adds features read at the forecast origin.
BUNDLE_FORMAT_VERSION = 3
SERVING_FEATURE_COLUMNS = [*BASE_FEATURE_COLUMNS, *ORIGIN_FEATURE_COLUMNS]
MIN_HISTORY_HOURS = ORIGIN_WARMUP_HOURS
MAX_HORIZON_HOURS = 168
MODEL_FILENAMES = ("point.txt", "p10.txt", "p50.txt", "p90.txt")
DEFAULT_CALIBRATION_HOURS = 24 * 7 * 52
# Clients can request a forecast at any hour. Both steps share no factor with 168, so
# origins rotate through every hour of the week.
TRAINING_ORIGIN_STEP_HOURS = 47
CALIBRATION_ORIGIN_STEP_HOURS = 173
MAX_REFIT_HOURS = 4 * CALIBRATION_ORIGIN_STEP_HOURS
CALIBRATION_BLOCKS = 4


class BundleIntegrityError(ValueError):
    """Raised when a model bundle is incomplete, unexpected, or tampered with."""


class TrainingManifest(BaseModel):
    """Training-frame provenance captured in a serving manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    start: datetime
    end: datetime
    rows: int = Field(gt=0)
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ValidationManifest(BaseModel):
    """Out-of-sample diagnostics captured at package time.

    ``calibrated_interval_coverage`` is measured on the last ``evaluation_hours``.
    Each evaluated block uses a correction learned only from earlier blocks.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    calibration_hours: int = Field(gt=0)
    evaluation_hours: int = Field(gt=0)
    refit_hours: int = Field(gt=0)
    point_mae_mw: float = Field(ge=0)
    raw_interval_coverage: float = Field(ge=0, le=1)
    calibrated_interval_coverage: float = Field(ge=0, le=1)


class FallbackManifest(BaseModel):
    """Fallback strategy configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    seasonal_period: int = Field(gt=0)


class DriftReference(BaseModel):
    """Reference distribution used for online feature-drift diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    feature: str
    bin_edges: list[float]
    proportions: list[float]

    @model_validator(mode="after")
    def validate_bins(self) -> "DriftReference":
        """Validate a non-empty, finite histogram reference."""
        if len(self.bin_edges) != len(self.proportions) + 1:
            raise ValueError(
                "bin_edges must have exactly one more value than proportions"
            )
        if len(self.proportions) == 0 or not np.isclose(sum(self.proportions), 1.0):
            raise ValueError("proportions must be non-empty and sum to one")
        if (
            not np.isfinite(self.bin_edges).all()
            or not np.isfinite(self.proportions).all()
        ):
            raise ValueError("drift reference values must be finite")
        if any(
            self.bin_edges[index + 1] <= self.bin_edges[index]
            for index in range(len(self.bin_edges) - 1)
        ):
            raise ValueError("bin_edges must be strictly increasing")
        return self


class RuntimeManifest(BaseModel):
    """Runtime versions recorded for reproducibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    python: str
    lightgbm: str
    numpy: str
    pandas: str
    gridcast: str
    git_commit: str | None


class ModelManifest(BaseModel):
    """Strict JSON manifest for an immutable GridCast serving bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    bundle_format: int = BUNDLE_FORMAT_VERSION
    model_name: str = "gridcast-load"
    model_version: Annotated[
        str, Field(pattern=r"^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$")
    ]
    created_at: datetime
    feature_columns: list[str]
    horizon_hours: int = Field(ge=1, le=MAX_HORIZON_HOURS)
    min_history_hours: int = Field(ge=MIN_HISTORY_HOURS)
    calendar_timezone: str
    quantiles: list[float]
    conformal_correction_mw: float = Field(ge=0)
    training: TrainingManifest
    validation: ValidationManifest
    fallback: FallbackManifest
    drift_reference: DriftReference
    runtime: RuntimeManifest
    files: dict[str, str]

    @field_validator("created_at")
    @classmethod
    def validate_aware_datetime(cls, value: datetime) -> datetime:
        """Reject naive creation times."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @field_validator("calendar_timezone")
    @classmethod
    def validate_calendar_timezone(cls, value: str) -> str:
        """Require a timezone available on this host."""
        _load_timezone(value)
        return value

    @model_validator(mode="after")
    def validate_contract(self) -> "ModelManifest":
        """Validate bundle invariants that span manifest fields."""
        if self.bundle_format != BUNDLE_FORMAT_VERSION:
            raise ValueError(f"unsupported bundle format {self.bundle_format}")
        if self.model_name != "gridcast-load":
            raise ValueError("model_name must be gridcast-load")
        if self.feature_columns != SERVING_FEATURE_COLUMNS:
            raise ValueError("feature_columns must equal SERVING_FEATURE_COLUMNS")
        if self.quantiles != [LOWER_QUANTILE, MEDIAN_QUANTILE, UPPER_QUANTILE]:
            raise ValueError("quantiles must equal [0.1, 0.5, 0.9]")
        if set(self.files) != set(MODEL_FILENAMES):
            raise ValueError("files must contain exactly the required model files")
        if any(not _is_sha256(value) for value in self.files.values()):
            raise ValueError("all file hashes must be SHA-256 hex digests")
        return self


class TrainedBundle(BaseModel):
    """Fitted native boosters and immutable metadata ready to be written."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)
    manifest: ModelManifest
    point: Booster
    p10: Booster
    p50: Booster
    p90: Booster


class LoadedBundle(TrainedBundle):
    """Verified bundle loaded from a model directory."""

    directory: Path


def _load_timezone(name: str) -> ZoneInfo:
    """Return one IANA timezone or raise a clear validation error."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as error:
        raise ValueError(f"unknown timezone: {name}") from error


def _resolve_calendar(
    data: pd.DataFrame, timezone: str | None
) -> tuple[pd.DataFrame, str]:
    """Return data on its calendar clock together with the timezone name."""
    timestamps = data[Col.TIMESTAMP]
    if timezone is None:
        if timestamps.dt.tz is None:
            raise ValueError(
                "timezone is required when training timestamps have no timezone"
            )
        timezone = str(timestamps.dt.tz)
    zone = _load_timezone(timezone)
    if timestamps.dt.tz is None:
        return data, timezone
    return data.assign(**{Col.TIMESTAMP: timestamps.dt.tz_convert(zone)}), timezone


def _training_rows(
    features: pd.DataFrame, target: pd.Series, end: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Return rows from past origins whose whole horizon ends before ``end``."""
    rows, positions = build_origin_features(
        features,
        target,
        training_origins(end, end, MAX_HORIZON_HOURS, TRAINING_ORIGIN_STEP_HOURS),
        MAX_HORIZON_HOURS,
    )
    return rows, target.iloc[positions].reset_index(drop=True)


def _rolling_calibration_forecasts(
    features: pd.DataFrame,
    target: pd.Series,
    calibration_hours: int,
    refit_hours: int,
    n_estimators: int,
) -> pd.DataFrame:
    """Forecast consecutive blocks with models fitted only on earlier rows."""
    frames = []
    first = len(features) - calibration_hours
    for block, start in enumerate(range(first, len(features), refit_hours)):
        end = min(start + refit_hours, len(features))
        train_features, train_target = _training_rows(features, target, start)
        # Each origin reads only load observed before it, as in a client request.
        forecasts = [
            build_origin_features(
                features, target, [origin], min(MAX_HORIZON_HOURS, end - origin)
            )
            for origin in range(start, end, CALIBRATION_ORIGIN_STEP_HOURS)
        ]
        block_features = pd.concat([rows for rows, _ in forecasts], ignore_index=True)
        positions = np.concatenate([rows for _, rows in forecasts])
        point = LightGBMLoadForecaster(n_estimators=n_estimators).fit(
            train_features, train_target
        )
        quantiles = np.sort(
            np.column_stack(
                [
                    LightGBMQuantileForecaster(quantile, n_estimators=n_estimators)
                    .fit(train_features, train_target)
                    .predict(block_features)
                    for quantile in (LOWER_QUANTILE, MEDIAN_QUANTILE, UPPER_QUANTILE)
                ]
            ),
            axis=1,
        )
        frames.append(
            pd.DataFrame(
                {
                    "block": block,
                    "actual": target.iloc[positions].to_numpy(dtype=np.float64),
                    "point": point.predict(block_features),
                    "p10": quantiles[:, 0],
                    "p90": quantiles[:, 2],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _correction(forecasts: pd.DataFrame) -> float:
    return conformal_correction(
        forecasts["actual"].to_numpy(dtype=np.float64),
        forecasts["p10"].to_numpy(dtype=np.float64),
        forecasts["p90"].to_numpy(dtype=np.float64),
    )


def _validation_summary(
    forecasts: pd.DataFrame, calibration_hours: int, refit_hours: int
) -> ValidationManifest:
    """Score the second half of the blocks with corrections from earlier blocks."""
    blocks = int(forecasts["block"].max()) + 1
    evaluated = []
    for block in range(blocks // 2, blocks):
        correction = _correction(forecasts.loc[forecasts["block"] < block])
        current = forecasts.loc[forecasts["block"] == block]
        evaluated.append(
            current.assign(
                lower=current["p10"] - correction, upper=current["p90"] + correction
            )
        )
    scored = pd.concat(evaluated, ignore_index=True)
    actual = scored["actual"].to_numpy(dtype=np.float64)
    return ValidationManifest(
        calibration_hours=calibration_hours,
        evaluation_hours=len(scored),
        refit_hours=refit_hours,
        point_mae_mw=mean_absolute_error(
            actual, scored["point"].to_numpy(dtype=np.float64)
        ),
        raw_interval_coverage=interval_coverage(
            actual,
            scored["p10"].to_numpy(dtype=np.float64),
            scored["p90"].to_numpy(dtype=np.float64),
        ),
        calibrated_interval_coverage=interval_coverage(
            actual,
            scored["lower"].to_numpy(dtype=np.float64),
            scored["upper"].to_numpy(dtype=np.float64),
        ),
    )


def train_bundle(
    data: pd.DataFrame,
    model_version: str,
    *,
    timezone: str | None = None,
    n_estimators: int = 300,
    calibration_hours: int = DEFAULT_CALIBRATION_HOURS,
    git_commit: str | None = None,
) -> TrainedBundle:
    """Train, calibrate, and refit the four models used by the serving runtime.

    The trailing calibration period is forecast in consecutive blocks, refitting
    on earlier rows before each block. Within a block, each origin forecasts up to
    168 hours from the load observed before it. The final conformal correction uses
    every block. Reported coverage uses only corrections learned before each evaluated
    block. All estimators are then refit on origins from the whole history.

    Parameters
    ----------
    data : pandas.DataFrame
        Canonical regular hourly training data.
    model_version : str
        Semantic version assigned to this immutable model artifact.
    timezone : str, optional
        IANA timezone of the calendar features. Required when timestamps have no
        timezone, in which case they are read as local time in this timezone.
    n_estimators : int, default=300
        LightGBM boosting iterations per model.
    calibration_hours : int, default=8736
        Trailing observations used for calibration. The default covers one year,
        so the correction sees every season.
    git_commit : str, optional
        Source revision recorded in the runtime manifest.

    Returns
    -------
    TrainedBundle
        Fitted native boosters and a strict manifest.
    """
    validate_hourly_load(data)
    if n_estimators < 1 or calibration_hours < CALIBRATION_BLOCKS:
        raise ValueError(
            "n_estimators must be positive and calibration_hours at least "
            f"{CALIBRATION_BLOCKS}"
        )
    calendar_data, calendar_timezone = _resolve_calendar(data, timezone)
    features = build_forecast_features(calendar_data)[BASE_FEATURE_COLUMNS]
    target = data[Col.TARGET].astype(float)
    if len(data) < ORIGIN_WARMUP_HOURS + MAX_HORIZON_HOURS + calibration_hours:
        raise ValueError("insufficient complete rows for training and calibration")
    refit_hours = min(MAX_REFIT_HOURS, calibration_hours // CALIBRATION_BLOCKS)
    calibration = _rolling_calibration_forecasts(
        features, target, calibration_hours, refit_hours, n_estimators
    )
    correction = _correction(calibration)
    train_features, train_target = _training_rows(features, target, len(data))
    refit_point = LightGBMLoadForecaster(n_estimators=n_estimators).fit(
        train_features, train_target
    )
    refit_quantiles = [
        LightGBMQuantileForecaster(quantile, n_estimators=n_estimators).fit(
            train_features, train_target
        )
        for quantile in (LOWER_QUANTILE, MEDIAN_QUANTILE, UPPER_QUANTILE)
    ]
    lag_values = features["lag_168h"].dropna().to_numpy(dtype=float)
    edges = np.quantile(lag_values, np.linspace(0.0, 1.0, 11)).tolist()
    # Quantile ties are common in small synthetic sets; make edges strictly increasing.
    for index in range(1, len(edges)):
        edges[index] = max(edges[index], np.nextafter(edges[index - 1], np.inf))
    counts, _ = np.histogram(lag_values, bins=edges)
    manifest = ModelManifest(
        model_version=model_version,
        created_at=datetime.now(UTC),
        feature_columns=list(SERVING_FEATURE_COLUMNS),
        horizon_hours=MAX_HORIZON_HOURS,
        min_history_hours=MIN_HISTORY_HOURS,
        calendar_timezone=calendar_timezone,
        quantiles=[LOWER_QUANTILE, MEDIAN_QUANTILE, UPPER_QUANTILE],
        conformal_correction_mw=correction,
        training=TrainingManifest(
            start=data[Col.TIMESTAMP].iloc[0],
            end=data[Col.TIMESTAMP].iloc[-1],
            rows=len(data),
            data_sha256=dataframe_sha256(data),
        ),
        validation=_validation_summary(calibration, calibration_hours, refit_hours),
        fallback=FallbackManifest(seasonal_period=168),
        drift_reference=DriftReference(
            feature="lag_168h",
            bin_edges=edges,
            proportions=(counts / counts.sum()).astype(float).tolist(),
        ),
        runtime=RuntimeManifest(
            python=platform.python_version(),
            lightgbm=lightgbm.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            gridcast=getattr(gridcast, "__version__", "0.1.0"),
            git_commit=git_commit,
        ),
        files=dict.fromkeys(MODEL_FILENAMES, "0" * 64),
    )
    return TrainedBundle(
        manifest=manifest,
        point=refit_point.booster,
        p10=refit_quantiles[0].booster,
        p50=refit_quantiles[1].booster,
        p90=refit_quantiles[2].booster,
    )


def write_bundle(trained: TrainedBundle, directory: Path) -> Path:
    """Atomically write a native-LightGBM bundle into an empty directory."""
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty bundle directory: {directory}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    boosters = (trained.point, trained.p10, trained.p50, trained.p90)
    hashes: dict[str, str] = {}
    for filename, booster in zip(MODEL_FILENAMES, boosters, strict=True):
        path = directory / filename
        booster.save_model(str(path))
        digest = file_sha256(path)
        if digest is None:
            raise RuntimeError(f"failed to write {filename}")
        hashes[filename] = digest
    manifest = trained.manifest.model_copy(update={"files": hashes})
    (directory / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return directory


def load_bundle(directory: Path) -> LoadedBundle:
    """Verify and load a native model bundle without executing serialized Python."""
    expected = set(MODEL_FILENAMES) | {"manifest.json"}
    if not directory.is_dir():
        raise BundleIntegrityError(f"bundle directory does not exist: {directory}")
    observed = {path.name for path in directory.iterdir()}
    if observed != expected:
        raise BundleIntegrityError("bundle files are missing or unexpected")
    try:
        payload: Any = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        manifest = ModelManifest.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise BundleIntegrityError(f"invalid bundle manifest: {error}") from error
    for filename, expected_hash in manifest.files.items():
        actual_hash = file_sha256(directory / filename)
        if actual_hash != expected_hash:
            raise BundleIntegrityError(f"checksum mismatch for {filename}")
    try:
        boosters = [
            Booster(model_file=str(directory / filename))
            for filename in MODEL_FILENAMES
        ]
    except lightgbm.basic.LightGBMError as error:
        raise BundleIntegrityError(f"could not load native model: {error}") from error
    return LoadedBundle(
        manifest=manifest,
        point=boosters[0],
        p10=boosters[1],
        p50=boosters[2],
        p90=boosters[3],
        directory=directory,
    )


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )
