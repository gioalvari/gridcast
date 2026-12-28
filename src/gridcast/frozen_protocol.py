import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, Self
from urllib.parse import parse_qsl, urlparse

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridcast.columns import Col
from gridcast.features import BASE_FEATURE_COLUMNS, HOLIDAY_FEATURE_COLUMNS
from gridcast.foundation_models import TIMESFM_2P5, TIMESFM_3
from gridcast.models import resolved_point_model_parameters
from gridcast.origin_features import ORIGIN_FEATURE_COLUMNS
from gridcast.provenance import dataframe_sha256

PROTOCOL_FEATURE_COLUMNS = [
    *BASE_FEATURE_COLUMNS,
    *HOLIDAY_FEATURE_COLUMNS,
    *ORIGIN_FEATURE_COLUMNS,
]
SHA256_PATTERN = r"^[0-9a-f]{64}$"
PJM_ENDPOINT = "https://api.pjm.com/api/v1/hrl_load_estimated"
ALLOWED_QUERY_PARAMETERS = {
    "datetime_beginning_utc",
    "download",
    "fields",
    "load_area",
    "order",
    "rowCount",
    "sort",
    "startRow",
}


class ProtocolModel(BaseModel):
    """Strict base model for frozen-evaluation protocol documents."""

    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=True)


class FrozenDataset(ProtocolModel):
    """Canonical dataset snapshot contract."""

    path: str = Field(min_length=1)
    raw_manifest_path: str = Field(min_length=1)
    source: Literal["PJM Data Miner hrl_load_estimated snapshot"]
    area: Literal["PJME"]
    license_scope: Literal["internal-use-only", "redistribution-approved"]
    timezone: Literal["UTC"]
    frequency: Literal["1h"]
    start_inclusive: datetime
    end_exclusive: datetime
    rows: int | None = Field(default=None, ge=1)
    columns: tuple[Literal["dte_reference_date"], Literal["load_mw"]]
    file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    dataframe_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    raw_manifest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    retrieved_at_utc: datetime | None = None


class RawChunk(ProtocolModel):
    """One raw PJM Data Miner response chunk."""

    path: str = Field(min_length=1)
    request_url: str = Field(
        pattern=r"^https://api\.pjm\.com/api/v1/hrl_load_estimated\?"
    )
    start_inclusive: datetime
    end_exclusive: datetime
    rows: int = Field(ge=1)
    sha256: str = Field(pattern=SHA256_PATTERN)


class RawSnapshotManifest(ProtocolModel):
    """Redacted raw-response provenance for one frozen dataset."""

    schema_version: Literal[1]
    source_endpoint: Literal["https://api.pjm.com/api/v1/hrl_load_estimated"]
    area: Literal["PJME"]
    retrieved_at_utc: datetime
    license_scope: Literal["internal-use-only", "redistribution-approved"]
    api_key_recorded: Literal[False]
    total_rows: int = Field(ge=1)
    chunks: list[RawChunk] = Field(min_length=1)


class FrozenSplit(ProtocolModel):
    """One explicit chronological split."""

    start_inclusive: datetime
    end_exclusive: datetime
    folds: int = Field(ge=1)


class FrozenSplits(ProtocolModel):
    """Fixed validation and evaluation windows."""

    horizon_hours: Literal[168]
    fold_step_hours: Literal[192]
    validation: FrozenSplit
    evaluation: FrozenSplit
    training_window: Literal["expanding_from_snapshot_start"]
    min_train_hours: Literal[43800]


class FrozenFeatures(ProtocolModel):
    """Leakage-safe feature-set identity."""

    set: Literal["base_holiday_origin_features_v1"]
    delayed_feature_hours: Literal[168]
    origin_feature_cutoff: Literal["last_hour_before_origin"]
    calendar_timezone: Literal["America/New_York"]
    training_origin_step_hours: Literal[47]
    columns: list[str] = Field(min_length=1)


class TabularCandidate(ProtocolModel):
    """Exact tabular backend identity and parameters."""

    model_name: Literal["lightgbm", "catboost"]
    package: Literal["lightgbm", "catboost"]
    package_version: str = Field(min_length=1)
    parameters: dict[str, bool | float | int | str]


class SelectionPolicy(ProtocolModel):
    """Validation-only tabular selection contract."""

    model_name: Literal["tabular_validation_selected_v1"]
    criterion: Literal["mean_validation_fold_mae"]
    tie_break: Literal["model_name_ascending"]
    selection_split: Literal["validation"]


class FoundationProtocolModel(ProtocolModel):
    """Pinned foundation checkpoint and execution identity."""

    model_name: Literal["timesfm_2_5_200m_zero_shot", "timesfm_3_0_zero_shot"]
    model_id: str = Field(min_length=1)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    package_version: str = Field(min_length=1)
    weights_license: str = Field(min_length=1)
    license_scope: Literal["permissive", "non-commercial-research"]
    context_length: Literal[1024]
    checkpoint_sha256: str = Field(pattern=SHA256_PATTERN)
    config_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    dependency_lock_sha256: str = Field(pattern=SHA256_PATTERN)
    parameters: dict[str, bool | float | int | str]


class FrozenModels(ProtocolModel):
    """Specified model and selection family."""

    daily_naive: dict[str, int | str]
    tabular_candidates: tuple[TabularCandidate, TabularCandidate]
    selection_policy: SelectionPolicy
    foundation_models: tuple[FoundationProtocolModel, FoundationProtocolModel]


class FrozenMetrics(ProtocolModel):
    """Primary and descriptive metric contract."""

    primary: Literal["weekly_mae_mw"]
    descriptive: tuple[
        Literal["aggregate_mae_mw"],
        Literal["rmse_mw"],
        Literal["mase"],
        Literal["weekly_win_rate"],
    ]
    mase_seasonal_period: Literal[168]
    mase_history: Literal["all_observed_before_origin"]
    rmse_aggregation: Literal["pooled_hourly"]
    weekly_win_ties: Literal["half_credit"]
    foundation_point_output: Literal["model_point_forecast"]
    unselected_tabular_evaluation: Literal["descriptive_only"]


class FrozenStatistics(ProtocolModel):
    """Fixed six-comparison block-bootstrap family."""

    family_models: tuple[
        Literal["seasonal_naive_24h"],
        Literal["tabular_validation_selected_v1"],
        Literal["timesfm_2_5_200m_zero_shot"],
        Literal["timesfm_3_0_zero_shot"],
    ]
    pairwise_family: Literal["all_pairs"]
    family_size: Literal[6]
    bootstrap_method: Literal["paired_circular_block"]
    block_length_folds: Literal[4]
    replicates: Literal[100000]
    seed: Literal[20260903]
    confidence_level: float = Field(ge=0.95, le=0.95)
    multiplicity: Literal["Bonferroni"]
    sensitivity_block_lengths: tuple[
        Literal[2], Literal[4], Literal[6], Literal[8], Literal[13], Literal[26]
    ]
    moving_block_sensitivity: Literal[4]
    estimand: Literal["mean_weekly_mae_difference"]
    contrast_orientation: Literal["reference_minus_candidate"]
    interval_method: Literal["two_sided_percentile"]
    quantile_method: Literal["linear"]
    superiority_rule: Literal["bonferroni_adjusted_lower_bound_above_zero"]


class FrozenIntervals(ProtocolModel):
    """Descriptive evaluation of 80% prediction intervals."""

    nominal_coverage: float = Field(ge=0.8, le=0.8)
    lower_quantile: float = Field(ge=0.1, le=0.1)
    upper_quantile: float = Field(ge=0.9, le=0.9)
    models: tuple[
        Literal["lightgbm"],
        Literal["timesfm_2_5_200m_zero_shot"],
        Literal["timesfm_3_0_zero_shot"],
    ]
    quantile_crossing: Literal["sort_quantiles"]
    calibration_method: Literal["conformalized_quantile_regression"]
    calibration_window: Literal["all_completed_folds_before_origin"]
    calibration_scope: Literal["one_correction_per_model"]
    reported_variants: tuple[Literal["raw"], Literal["calibrated"]]
    metrics: tuple[
        Literal["pooled_coverage"],
        Literal["mean_width_mw"],
        Literal["mean_interval_score_mw"],
        Literal["fold_coverage"],
    ]
    breakdowns: tuple[Literal["horizon_day"], Literal["meteorological_season"]]
    inference: Literal["descriptive_only"]


class OfficialAreaCheck(ProtocolModel):
    """Check that the official forecast area matches the target area."""

    window: Literal["validation"]
    statistic: Literal["absolute_mean_bias_percent"]
    maximum: float = Field(ge=2.0, le=2.0)
    on_failure: Literal["omit_comparison"]


class OfficialForecast(ProtocolModel):
    """Descriptive first-day comparison with the official PJM forecast."""

    source: Literal["PJM Data Miner load_frcstd_hist"]
    forecast_area: Literal["MIDATL"]
    issue_time_field: Literal["evaluated_at_utc"]
    target_time_field: Literal["forecast_hour_beginning_utc"]
    value_field: Literal["forecast_load_mw"]
    vintage: Literal["latest_issued_at_or_before_origin"]
    scored_horizon_hours: Literal[24]
    missing_hours: Literal["drop_fold_for_all_models"]
    area_check: OfficialAreaCheck
    models: tuple[
        Literal["seasonal_naive_24h"],
        Literal["tabular_validation_selected_v1"],
        Literal["timesfm_2_5_200m_zero_shot"],
        Literal["timesfm_3_0_zero_shot"],
    ]
    metric: Literal["first_day_mae_mw"]
    inference: Literal["descriptive_only"]


class FrozenExecution(ProtocolModel):
    """Execution safety settings."""

    frozen_git_tag: str = Field(min_length=1)
    require_clean_worktree: Literal[True]
    allow_overwrite: Literal[False]
    score_once: Literal[True]
    forecast_mode: Literal["weekly_prequential"]
    targets_revealed_after_each_fold: Literal[True]
    tabular_refit_each_fold: Literal[True]
    foundation_context_updates_each_fold: Literal[True]


class FreezeReceipt(ProtocolModel):
    """Audit identity of the committed draft used for freezing."""

    draft_protocol_sha256: str = Field(pattern=SHA256_PATTERN)
    git_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    frozen_at_utc: datetime


class FrozenEvaluationProtocol(ProtocolModel):
    """Complete immutable evaluation contract."""

    schema_uri: str = Field(alias="$schema", min_length=1)
    schema_version: Literal[1]
    protocol_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]+-v[0-9]+$")
    status: Literal["draft", "frozen"]
    dataset: FrozenDataset
    splits: FrozenSplits
    features: FrozenFeatures
    models: FrozenModels
    metrics: FrozenMetrics
    statistics: FrozenStatistics
    intervals: FrozenIntervals
    official_forecast: OfficialForecast
    execution: FrozenExecution
    freeze_receipt: FreezeReceipt | None = None

    @model_validator(mode="after")
    def validate_semantics(self) -> Self:
        """Cross-check dates, folds, features, models, and freeze state."""
        timestamps = (
            self.dataset.start_inclusive,
            self.dataset.end_exclusive,
            self.splits.validation.start_inclusive,
            self.splits.validation.end_exclusive,
            self.splits.evaluation.start_inclusive,
            self.splits.evaluation.end_exclusive,
        )
        if any(
            value.tzinfo is None or value.utcoffset() != timedelta(0)
            for value in timestamps
        ):
            raise ValueError("all protocol timestamps must be UTC-aware")
        if any(
            value.minute or value.second or value.microsecond for value in timestamps
        ):
            raise ValueError("all protocol timestamps must align to UTC hours")
        if list(self.features.columns) != PROTOCOL_FEATURE_COLUMNS:
            raise ValueError(
                "frozen feature columns must match PROTOCOL_FEATURE_COLUMNS"
            )
        if self.statistics.confidence_level != 0.95:
            raise ValueError("frozen confidence level must equal 0.95")
        if (
            self.splits.validation.end_exclusive
            != self.splits.evaluation.start_inclusive
        ):
            raise ValueError("validation and evaluation windows must be contiguous")
        for split in (self.splits.validation, self.splits.evaluation):
            if split.end_exclusive - split.start_inclusive != timedelta(
                hours=split.folds * self.splits.fold_step_hours
            ):
                raise ValueError("split duration must equal folds times fold step")
            if split.folds % 7 != 0:
                raise ValueError("each start weekday must have the same fold count")
        if self.dataset.end_exclusive != self.splits.evaluation.end_exclusive:
            raise ValueError("dataset must end exactly at the evaluation boundary")
        training_start = self.splits.validation.start_inclusive - timedelta(
            hours=self.splits.min_train_hours
        )
        if self.dataset.start_inclusive > training_start:
            raise ValueError("dataset does not cover the minimum training window")
        hashes = (
            self.dataset.file_sha256,
            self.dataset.dataframe_sha256,
            self.dataset.raw_manifest_sha256,
        )
        if self.status == "draft" and any(value is not None for value in hashes):
            raise ValueError("draft protocol cannot contain frozen dataset hashes")
        if self.status == "draft" and self.dataset.retrieved_at_utc is not None:
            raise ValueError("draft protocol cannot contain retrieval time")
        if self.status == "draft" and self.freeze_receipt is not None:
            raise ValueError("draft protocol cannot contain a freeze receipt")
        if self.status == "frozen" and (
            self.dataset.rows is None
            or self.dataset.retrieved_at_utc is None
            or any(value is None for value in hashes)
        ):
            raise ValueError("frozen protocol requires row count and dataset hashes")
        if self.status == "frozen" and self.freeze_receipt is None:
            raise ValueError("frozen protocol requires a freeze receipt")
        expected_rows = int(
            (self.dataset.end_exclusive - self.dataset.start_inclusive).total_seconds()
            / 3600
        )
        if self.dataset.rows is not None and self.dataset.rows != expected_rows:
            raise ValueError("dataset row count must match its UTC interval")
        candidate_names = [item.model_name for item in self.models.tabular_candidates]
        if candidate_names != ["lightgbm", "catboost"]:
            raise ValueError("tabular candidate order or identity is invalid")
        foundation_names = [item.model_name for item in self.models.foundation_models]
        if foundation_names != [
            "timesfm_2_5_200m_zero_shot",
            "timesfm_3_0_zero_shot",
        ]:
            raise ValueError("foundation model order or identity is invalid")
        if self.schema_uri != "../schemas/frozen-evaluation-protocol-v1.schema.json":
            raise ValueError("protocol schema URI is invalid")
        if self.execution.frozen_git_tag != f"one-shot/{self.protocol_id}-frozen":
            raise ValueError("frozen Git tag must match protocol ID")
        if self.models.daily_naive != {
            "model_name": "seasonal_naive_24h",
            "seasonal_period": 24,
        }:
            raise ValueError("daily naive model contract is invalid")
        expected_tabular = resolved_point_model_parameters(300)
        for candidate in self.models.tabular_candidates:
            if candidate.package != candidate.model_name:
                raise ValueError("tabular model package and identity must match")
            if (
                candidate.package_version
                != {
                    "lightgbm": "4.7.0",
                    "catboost": "1.2.10",
                }[candidate.model_name]
            ):
                raise ValueError("tabular package version is invalid")
            if candidate.parameters != expected_tabular[candidate.model_name]:
                raise ValueError("tabular model parameters do not match registry")
        expected_foundation = (
            (
                TIMESFM_2P5,
                "permissive",
                "93dd242c1197f9153ac053b3491eb86811cef5bd229a1381bf89693b87895963",
                {
                    "per_core_batch_size": 1,
                    "normalize_inputs": True,
                    "use_continuous_quantile_head": True,
                    "force_flip_invariance": True,
                    "infer_is_positive": True,
                    "fix_quantile_crossing": True,
                    "torch_compile": True,
                },
            ),
            (
                TIMESFM_3,
                "non-commercial-research",
                "0110f11469c7cca400538657bc3bf23a442023ec675be9e80ee89e307cdf207b",
                {
                    "per_core_batch_size": 1,
                    "return_quantiles": True,
                    "use_symmetric_averaging": True,
                    "make_positive": True,
                    "sort_quantiles": True,
                    "use_znorm": False,
                    "padding_mode": "none",
                },
            ),
        )
        for configured, (identity, scope, lock_digest, parameters) in zip(
            self.models.foundation_models,
            expected_foundation,
            strict=True,
        ):
            if (
                configured.model_id != identity.model_id
                or configured.model_revision != identity.model_revision
                or configured.package_version != identity.package_version
                or configured.weights_license != identity.weights_license
                or configured.license_scope != scope
                or configured.checkpoint_sha256 != identity.checkpoint_sha256
                or configured.config_sha256 != identity.config_sha256
                or configured.dependency_lock_sha256 != lock_digest
                or configured.parameters != parameters
            ):
                raise ValueError("foundation model contract does not match registry")
        return self


def load_frozen_protocol(path: Path) -> FrozenEvaluationProtocol:
    """Load and validate one protocol JSON document."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("$schema") != "../schemas/frozen-evaluation-protocol-v1.schema.json":
        raise ValueError("protocol schema URI is invalid")
    schema_path = (path.parent / str(payload.get("$schema", ""))).resolve()
    schema = json.loads(_read_regular_file(schema_path).decode("utf-8"))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    return FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))


def protocol_sha256(path: Path) -> str:
    """Return the SHA-256 of the exact tracked protocol bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_regular_file(path: Path) -> bytes:
    """Read one regular non-symlink file into an immutable byte snapshot."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except (FileNotFoundError, OSError) as error:
        raise ValueError(
            f"frozen input must be a regular non-symlink file: {path}"
        ) from error
    try:
        before = os.fstat(descriptor)
        if not path.is_file():
            raise ValueError(f"frozen input must be a regular file: {path}")
        with os.fdopen(os.dup(descriptor), "rb") as source:
            payload = source.read()
        after = os.fstat(descriptor)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"frozen input changed while being read: {path}")
        return payload
    finally:
        os.close(descriptor)


def _parquet_from_bytes(payload: bytes) -> pd.DataFrame:
    """Decode one canonical Parquet byte snapshot."""
    return pd.read_parquet(io.BytesIO(payload))


def _validate_dataset_frame(
    data: pd.DataFrame,
    protocol: FrozenEvaluationProtocol,
) -> pd.DataFrame:
    if list(data.columns) != [Col.TIMESTAMP, Col.TARGET]:
        raise ValueError("frozen dataset columns or order do not match protocol")
    timestamps = data[Col.TIMESTAMP]
    if (
        not isinstance(timestamps.dtype, pd.DatetimeTZDtype)
        or str(timestamps.dt.tz) != "UTC"
    ):
        raise ValueError("frozen dataset timestamps must be timezone-aware UTC")
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise ValueError("frozen dataset timestamps must be unique and non-null")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("frozen dataset timestamps must be increasing")
    if len(data) > 1 and not timestamps.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("frozen dataset must have complete hourly UTC coverage")
    expected_start = pd.Timestamp(protocol.dataset.start_inclusive)
    expected_end = pd.Timestamp(protocol.dataset.end_exclusive)
    if data.empty or timestamps.iloc[0] != expected_start:
        raise ValueError("frozen dataset start does not match protocol")
    if timestamps.iloc[-1] + pd.Timedelta(hours=1) != expected_end:
        raise ValueError("frozen dataset end does not match protocol")
    expected_rows = int((expected_end - expected_start).total_seconds() / 3600)
    if len(data) != expected_rows:
        raise ValueError("frozen dataset row count does not match UTC boundaries")
    if not pd.api.types.is_numeric_dtype(data[Col.TARGET]):
        raise ValueError("frozen target must use a numeric dtype")
    target = data[Col.TARGET].to_numpy(dtype=np.float64)
    if not np.isfinite(target).all() or np.any(target <= 0.0):
        raise ValueError("frozen target must contain finite positive values")
    return data.reset_index(drop=True)


def validate_frozen_dataset(
    path: Path,
    protocol: FrozenEvaluationProtocol,
) -> pd.DataFrame:
    """Validate a local authorized snapshot against the protocol contract."""
    return _validate_dataset_frame(
        _parquet_from_bytes(_read_regular_file(path)), protocol
    )


def _validate_request_url(request_url: str, chunk: RawChunk) -> None:
    parsed = urlparse(request_url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "api.pjm.com"
        or parsed.path != "/api/v1/hrl_load_estimated"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError("raw request URL must target the official PJM endpoint")
    parameters = parse_qsl(parsed.query, keep_blank_values=True)
    if len({name for name, _ in parameters}) != len(parameters):
        raise ValueError("raw request URL contains duplicate parameters")
    names = {name for name, _ in parameters}
    if names.difference(ALLOWED_QUERY_PARAMETERS):
        raise ValueError("raw request URL contains an unapproved parameter")
    values = dict(parameters)
    if values.get("load_area") != "PJME":
        raise ValueError("raw request URL must filter load_area=PJME")
    if values.get("sort") not in {None, "datetime_beginning_utc"}:
        raise ValueError("raw request URL sort must use datetime_beginning_utc")
    if values.get("order") not in {None, "asc"}:
        raise ValueError("raw request URL order must be ascending")
    fields = values.get("fields")
    if fields is not None and fields != (
        "datetime_beginning_utc;load_area;estimated_load_hourly"
    ):
        raise ValueError("raw request URL fields are invalid")
    for name in ("rowCount", "startRow"):
        if re.fullmatch(r"[0-9]+", values.get(name, "")) is None:
            raise ValueError(f"raw request URL {name} must be numeric")
    if values.get("download") not in {None, "true"}:
        raise ValueError("raw request URL download must be true")
    if values["startRow"] != "1":
        raise ValueError("raw request URL startRow must equal one")
    if int(values["rowCount"]) < chunk.rows:
        raise ValueError("raw request rowCount cannot be smaller than chunk rows")
    date_filter = values.get("datetime_beginning_utc")
    if date_filter is None or re.fullmatch(r"[0-9/: +\-TZto]+", date_filter) is None:
        raise ValueError("raw request URL date filter is invalid")
    expected_start = chunk.start_inclusive.astimezone(UTC).strftime("%m/%d/%Y %H:%M")
    expected_end = (
        (chunk.end_exclusive - timedelta(hours=1))
        .astimezone(UTC)
        .strftime("%m/%d/%Y %H:%M")
    )
    if date_filter != f"{expected_start} to {expected_end}":
        raise ValueError("raw request date filter does not match chunk interval")


def _normalize_raw_records(records: list[object]) -> pd.DataFrame:
    """Normalize one PJM raw JSON list to the canonical two-column schema."""
    if not records or any(not isinstance(record, dict) for record in records):
        raise ValueError("raw PJM response must contain record objects")
    rows = []
    for item in records:
        assert isinstance(item, dict)
        if item.get("load_area") != "PJME":
            raise ValueError("raw PJM response contains a non-PJME area")
        rows.append(
            {
                Col.TIMESTAMP: item.get("datetime_beginning_utc"),
                Col.TARGET: item.get("estimated_load_hourly"),
            }
        )
    data = pd.DataFrame(rows)
    data[Col.TIMESTAMP] = pd.to_datetime(data[Col.TIMESTAMP], utc=True, errors="coerce")
    data[Col.TARGET] = pd.to_numeric(data[Col.TARGET], errors="coerce")
    return data


def validate_raw_manifest(
    path: Path,
    protocol: FrozenEvaluationProtocol,
    root: Path | None = None,
) -> tuple[RawSnapshotManifest, pd.DataFrame, bytes]:
    """Validate raw PJM provenance and return its canonical source rows."""
    manifest_bytes = _read_regular_file(path)
    manifest = RawSnapshotManifest.model_validate_json(manifest_bytes)
    if manifest.area != protocol.dataset.area:
        raise ValueError("raw manifest area does not match protocol")
    if manifest.license_scope != protocol.dataset.license_scope:
        raise ValueError("raw manifest license scope does not match protocol")
    if (
        manifest.retrieved_at_utc.tzinfo is None
        or manifest.retrieved_at_utc.utcoffset() != timedelta(0)
    ):
        raise ValueError("raw retrieval timestamp must be UTC-aware")
    if manifest.retrieved_at_utc < protocol.dataset.end_exclusive:
        raise ValueError("raw retrieval must not precede the dataset end")
    if any(
        value.tzinfo is None or value.utcoffset() != timedelta(0)
        for chunk in manifest.chunks
        for value in (chunk.start_inclusive, chunk.end_exclusive)
    ):
        raise ValueError("raw chunk timestamps must be UTC-aware")
    ordered = sorted(manifest.chunks, key=lambda chunk: chunk.start_inclusive)
    if ordered[0].start_inclusive != protocol.dataset.start_inclusive:
        raise ValueError("raw manifest does not start at dataset boundary")
    if ordered[-1].end_exclusive != protocol.dataset.end_exclusive:
        raise ValueError("raw manifest does not end at dataset boundary")
    if any(
        left.end_exclusive != right.start_inclusive
        for left, right in zip(ordered, ordered[1:], strict=False)
    ):
        raise ValueError("raw manifest chunks must be contiguous")
    canonical_frames: list[pd.DataFrame] = []
    for chunk in ordered:
        if chunk.end_exclusive <= chunk.start_inclusive:
            raise ValueError("raw chunk interval must be positive")
        _validate_request_url(chunk.request_url, chunk)
        raw_path = (
            _resolve_declared_path(root, chunk.path)
            if root is not None
            else Path(chunk.path)
        )
        payload = _read_regular_file(raw_path)
        if hashlib.sha256(payload).hexdigest() != chunk.sha256:
            raise ValueError(f"raw chunk digest does not match: {chunk.path}")
        decoded = json.loads(payload)
        if not isinstance(decoded, list):
            raise ValueError("raw PJM response must contain a JSON list")
        canonical = _normalize_raw_records(decoded)
        if len(canonical) != chunk.rows:
            raise ValueError("raw chunk row count does not match its payload")
        expected_rows = int(
            (chunk.end_exclusive - chunk.start_inclusive).total_seconds() / 3600
        )
        if chunk.rows != expected_rows:
            raise ValueError("raw chunk rows do not match its hourly interval")
        if canonical[Col.TIMESTAMP].iloc[0] != pd.Timestamp(chunk.start_inclusive):
            raise ValueError("raw chunk payload start does not match manifest")
        if canonical[Col.TIMESTAMP].iloc[-1] + pd.Timedelta(hours=1) != pd.Timestamp(
            chunk.end_exclusive
        ):
            raise ValueError("raw chunk payload end does not match manifest")
        canonical_frames.append(canonical)
    if sum(chunk.rows for chunk in ordered) != manifest.total_rows:
        raise ValueError("raw manifest row total does not match chunks")
    combined = pd.concat(canonical_frames, ignore_index=True)
    return manifest, combined, manifest_bytes


def _repo_root(protocol_path: Path) -> Path:
    result = subprocess.run(
        ["git", "-C", str(protocol_path.parent), "rev-parse", "--show-toplevel"],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError("protocol must be inside a Git repository")
    return Path(result.stdout.strip()).resolve()


def _resolve_declared_path(root: Path, declared: str) -> Path:
    candidate = Path(declared)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("frozen paths must be repository-relative without traversal")
    lexical = root / candidate
    if lexical.is_symlink():
        raise ValueError("frozen inputs must be regular non-symlink files")
    resolved = lexical.resolve(strict=True)
    allowed = (root / "data" / "frozen").resolve()
    if not resolved.is_relative_to(allowed) or resolved.is_symlink():
        raise ValueError("frozen inputs must be regular files under data/frozen")
    return resolved


def _assert_freeze_git_guards(root: Path, protocol_path: Path) -> str:
    relative = protocol_path.resolve().relative_to(root)
    if not _git_success(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", str(relative)]
    ):
        raise ValueError("protocol must be tracked before freezing")
    if not _git_success(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", str(relative)]
    ):
        raise ValueError("protocol must match its committed HEAD version")
    status = _git_output(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"]
    )
    allowed_lock = f"?? {protocol_path.with_suffix('.freeze.lock').relative_to(root)}"
    status_lines = [] if status is None else status.splitlines()
    if any(line != allowed_lock for line in status_lines):
        raise ValueError("worktree must be clean before freezing")
    commit = _git_output(["git", "-C", str(root), "rev-parse", "HEAD"])
    if commit is None:
        raise ValueError("Git commit is unavailable")
    return commit


def freeze_protocol(
    protocol_path: Path,
    dataset_path: Path,
    raw_manifest_path: Path,
) -> FrozenEvaluationProtocol:
    """Freeze a committed draft using verified local snapshots, without models."""
    if protocol_path.is_symlink():
        raise ValueError("protocol must be a regular non-symlink file")
    protocol_path = protocol_path.resolve(strict=True)
    root = _repo_root(protocol_path)
    original_protocol_bytes = _read_regular_file(protocol_path)
    protocol = FrozenEvaluationProtocol.model_validate_json(original_protocol_bytes)
    if protocol.status != "draft":
        raise ValueError("only a draft protocol can be frozen")
    lock_path = protocol_path.with_suffix(".freeze.lock")
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError("protocol freeze is already in progress") from error
    os.close(lock_fd)
    temporary_path: Path | None = None
    try:
        draft_commit = _assert_freeze_git_guards(root, protocol_path)
        declared_dataset = _resolve_declared_path(root, protocol.dataset.path)
        declared_manifest = _resolve_declared_path(
            root, protocol.dataset.raw_manifest_path
        )
        provided_dataset = (
            dataset_path if dataset_path.is_absolute() else root / dataset_path
        ).resolve(strict=True)
        provided_manifest = (
            raw_manifest_path
            if raw_manifest_path.is_absolute()
            else root / raw_manifest_path
        ).resolve(strict=True)
        if provided_dataset != declared_dataset:
            raise ValueError("dataset path does not match the protocol")
        if provided_manifest != declared_manifest:
            raise ValueError("raw manifest path does not match the protocol")
        dataset_bytes = _read_regular_file(declared_dataset)
        data = _validate_dataset_frame(_parquet_from_bytes(dataset_bytes), protocol)
        raw_manifest, raw_data, manifest_bytes = validate_raw_manifest(
            declared_manifest, protocol, root
        )
        if raw_manifest.retrieved_at_utc > datetime.now(UTC):
            raise ValueError("raw retrieval timestamp cannot be in the future")
        raw_data = _validate_dataset_frame(raw_data, protocol)
        if not data.equals(raw_data):
            raise ValueError("normalized dataset does not match canonical raw records")
        if raw_manifest.total_rows != len(data):
            raise ValueError("raw manifest total rows do not match frozen dataset")
        if _read_regular_file(protocol_path) != original_protocol_bytes:
            raise ValueError("protocol changed during freeze")

        payload = protocol.model_dump(mode="json", by_alias=True)
        payload["status"] = "frozen"
        dataset = payload["dataset"]
        if not isinstance(dataset, dict):
            raise ValueError("protocol dataset payload must be an object")
        dataset["rows"] = len(data)
        dataset["file_sha256"] = hashlib.sha256(dataset_bytes).hexdigest()
        dataset["dataframe_sha256"] = dataframe_sha256(data)
        dataset["raw_manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        dataset["retrieved_at_utc"] = raw_manifest.retrieved_at_utc.isoformat()
        payload["freeze_receipt"] = {
            "draft_protocol_sha256": hashlib.sha256(
                original_protocol_bytes
            ).hexdigest(),
            "git_commit": draft_commit,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
        }
        frozen = FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
        serialized = (json.dumps(payload, indent=2) + "\n").encode()
        schema_path = (protocol_path.parent / frozen.schema_uri).resolve()
        schema = json.loads(_read_regular_file(schema_path).decode("utf-8"))
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
        with tempfile.NamedTemporaryFile(
            dir=protocol_path.parent,
            prefix=f".{protocol_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, protocol_path)
        directory_fd = os.open(protocol_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return frozen
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)


def protocol_status(path: Path) -> dict[str, object]:
    """Return a non-executing protocol status summary."""
    protocol_path = path.resolve(strict=True)
    protocol = load_frozen_protocol(protocol_path)
    root = _repo_root(protocol_path)
    relative = protocol_path.relative_to(root)
    tracked = _git_success(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", str(relative)]
    )
    matches_head = tracked and _git_success(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", str(relative)]
    )
    commit = _git_output(["git", "-C", str(root), "rev-parse", "HEAD"])
    tagged_commit = _git_output(
        [
            "git",
            "-C",
            str(root),
            "rev-parse",
            f"refs/tags/{protocol.execution.frozen_git_tag}^{{commit}}",
        ]
    )
    dirty = bool(
        _git_output(
            [
                "git",
                "-C",
                str(root),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ]
        )
    )
    return {
        "protocol_id": protocol.protocol_id,
        "status": protocol.status,
        "protocol_sha256": protocol_sha256(protocol_path),
        "dataset_path": protocol.dataset.path,
        "dataset_frozen": protocol.status == "frozen",
        "protocol_tracked": tracked,
        "protocol_matches_head": matches_head,
        "worktree_clean": not dirty,
        "git_commit": commit,
        "frozen_tag": protocol.execution.frozen_git_tag,
        "frozen_tag_matches_head": bool(commit and tagged_commit == commit),
        "evaluation_start": protocol.splits.evaluation.start_inclusive.astimezone(
            UTC
        ).isoformat(),
        "evaluation_end": protocol.splits.evaluation.end_exclusive.astimezone(
            UTC
        ).isoformat(),
        "model_execution_allowed": False,
    }


def _git_success(command: list[str]) -> bool:
    """Return whether a Git guard command succeeds."""
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def _git_output(command: list[str]) -> str | None:
    """Return stripped Git output or ``None`` when unavailable."""
    result = subprocess.run(command, capture_output=True, check=False, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None
