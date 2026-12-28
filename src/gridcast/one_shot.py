"""Gated execution of a frozen one-shot protocol, up to unscored forecasts."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gridcast.baselines import SeasonalNaiveForecaster
from gridcast.columns import Col
from gridcast.features import build_forecast_features, build_holiday_features
from gridcast.foundation import FoundationForecaster
from gridcast.frozen_protocol import (
    FrozenEvaluationProtocol,
    _parquet_from_bytes,
    _read_regular_file,
    _repo_root,
    _resolve_declared_path,
    _validate_dataset_frame,
    load_frozen_protocol,
    protocol_sha256,
    protocol_status,
)
from gridcast.metrics import mean_absolute_error
from gridcast.models import LightGBMQuantileForecaster, create_point_forecaster
from gridcast.origin_features import build_origin_features, training_origins
from gridcast.provenance import dataframe_sha256

Split = Literal["validation", "evaluation"]
SPLITS: tuple[Split, ...] = ("validation", "evaluation")
TABULAR = "tabular"
ARMED = "armed"
SELECTION = "selection"
RECEIPT_FILE = "receipt.json"
FORECAST_FILE = "forecasts.parquet"
FORECAST_COLUMNS = [
    Col.FOLD.value,
    Col.TIMESTAMP.value,
    Col.MODEL.value,
    Col.PREDICTION.value,
    Col.P10.value,
    Col.P90.value,
]


def run_directory(protocol_path: Path, protocol: FrozenEvaluationProtocol) -> Path:
    """Return the only run directory allowed for a protocol."""
    root = _repo_root(protocol_path.resolve(strict=True))
    return root / "data" / "frozen" / "runs" / protocol.protocol_id


def forecast_groups(protocol: FrozenEvaluationProtocol) -> dict[str, list[str]]:
    """Return the models stored together in each forecast artifact."""
    tabular = [str(protocol.models.daily_naive["model_name"])]
    tabular += [item.model_name for item in protocol.models.tabular_candidates]
    foundation = [item.model_name for item in protocol.models.foundation_models]
    return {TABULAR: tabular, **{name: [name] for name in foundation}}


def run_state(protocol_path: Path) -> str:
    """Derive the protocol state from its status and published artifacts."""
    protocol = load_frozen_protocol(protocol_path)
    run = run_directory(protocol_path, protocol)
    if not run.exists():
        return protocol.status
    if not (run / ARMED).exists():
        return "invalid"
    groups = forecast_groups(protocol)
    done = {
        (split, group)
        for split in SPLITS
        for group in groups
        if (run / f"{split}-{group}").exists()
    }
    if not (run / SELECTION).exists():
        return "armed"
    if len(done) == len(SPLITS) * len(groups):
        return "ready_to_score"
    if any(split == "evaluation" for split, _ in done):
        return "forecasting"
    return "selected"


def _require_frozen_head(
    protocol_path: Path,
) -> tuple[FrozenEvaluationProtocol, dict[str, object]]:
    """Require the tagged, committed frozen protocol in a clean worktree."""
    protocol = load_frozen_protocol(protocol_path)
    if protocol.status != "frozen":
        raise ValueError("protocol must be frozen")
    status = protocol_status(protocol_path)
    if not status["protocol_matches_head"] or not status["worktree_clean"]:
        raise ValueError("frozen protocol must be committed in a clean worktree")
    if not status["frozen_tag_matches_head"]:
        raise ValueError(f"tag {protocol.execution.frozen_git_tag} must point to HEAD")
    return protocol, status


def _load_dataset(
    protocol_path: Path, protocol: FrozenEvaluationProtocol
) -> pd.DataFrame:
    """Load the snapshot from the same bytes whose digest is checked."""
    root = _repo_root(protocol_path.resolve(strict=True))
    payload = _read_regular_file(_resolve_declared_path(root, protocol.dataset.path))
    if hashlib.sha256(payload).hexdigest() != protocol.dataset.file_sha256:
        raise ValueError("dataset does not match the frozen file digest")
    data = _validate_dataset_frame(_parquet_from_bytes(payload), protocol)
    if dataframe_sha256(data) != protocol.dataset.dataframe_sha256:
        raise ValueError("dataset does not match the frozen content digest")
    return data


def _publish(
    run: Path,
    name: str,
    receipt: dict[str, object],
    forecasts: pd.DataFrame | None = None,
) -> None:
    """Publish one complete step; an existing step is never replaced."""
    destination = run / name
    if destination.exists():
        raise ValueError(f"step {name} already exists and will not be replaced")
    run.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=run))
    try:
        if forecasts is not None:
            path = staging / FORECAST_FILE
            forecasts.to_parquet(path, index=False)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            receipt = receipt | {"forecasts_sha256": digest, "rows": len(forecasts)}
        receipt = receipt | {"created_at_utc": datetime.now(UTC).isoformat()}
        (staging / RECEIPT_FILE).write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        # Renaming onto a published, non-empty directory fails.
        os.rename(staging, destination)
    except OSError as error:
        if destination.exists():
            raise ValueError(f"step {name} was published by another run") from error
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _read_receipt(run: Path, name: str) -> dict[str, object]:
    payload = json.loads(_read_regular_file(run / name / RECEIPT_FILE))
    if not isinstance(payload, dict):
        raise ValueError(f"receipt of step {name} must be an object")
    return payload


def _identity(protocol_path: Path, status: dict[str, object]) -> dict[str, object]:
    return {
        "protocol_sha256": protocol_sha256(protocol_path),
        "git_commit": status["git_commit"],
    }


def arm_protocol(protocol_path: Path, confirmed_sha256: str) -> None:
    """Open the single run of a frozen protocol after manual confirmation.

    Parameters
    ----------
    protocol_path : Path
        Frozen protocol committed at the declared tag.
    confirmed_sha256 : str
        Protocol digest typed by the operator.
    """
    protocol, status = _require_frozen_head(protocol_path)
    run = run_directory(protocol_path, protocol)
    if run.exists():
        raise ValueError("this protocol already has a run")
    if re.fullmatch(r"[0-9a-f]{64}", confirmed_sha256) is None or (
        confirmed_sha256 != protocol_sha256(protocol_path)
    ):
        raise ValueError("confirmed SHA-256 does not match the protocol")
    root = _repo_root(protocol_path.resolve(strict=True))
    manifest = _read_regular_file(
        _resolve_declared_path(root, protocol.dataset.raw_manifest_path)
    )
    if hashlib.sha256(manifest).hexdigest() != protocol.dataset.raw_manifest_sha256:
        raise ValueError("raw manifest does not match the frozen digest")
    _load_dataset(protocol_path, protocol)
    _require_packages(protocol)
    _publish(run, ARMED, _identity(protocol_path, status))


def _require_packages(protocol: FrozenEvaluationProtocol) -> None:
    for candidate in protocol.models.tabular_candidates:
        installed = version(candidate.package)
        if installed != candidate.package_version:
            raise ValueError(
                f"{candidate.package} {candidate.package_version} is required, "
                f"found {installed}"
            )


def authorize_step(
    protocol_path: Path, split: Split, group: str
) -> tuple[FrozenEvaluationProtocol, Path, dict[str, object]]:
    """Check every gate for one forecast step before any model is loaded.

    Returns
    -------
    tuple
        Protocol, run directory, and identity recorded in step receipts.
    """
    protocol, run, identity = _require_armed(protocol_path)
    if split not in SPLITS or group not in forecast_groups(protocol):
        raise ValueError("unknown forecast step")
    if (run / f"{split}-{group}").exists():
        raise ValueError(f"step {split}-{group} already exists")
    if split == "evaluation" and not (run / SELECTION).exists():
        raise ValueError("evaluation forecasts require the validation selection")
    return protocol, run, identity


def _require_armed(
    protocol_path: Path,
) -> tuple[FrozenEvaluationProtocol, Path, dict[str, object]]:
    protocol, status = _require_frozen_head(protocol_path)
    run = run_directory(protocol_path, protocol)
    if not (run / ARMED).exists():
        raise ValueError("protocol must be armed first")
    identity = _identity(protocol_path, status)
    receipt = _read_receipt(run, ARMED)
    if any(receipt.get(key) != value for key, value in identity.items()):
        raise ValueError("code or protocol changed after arming")
    return protocol, run, identity


def fold_origins(protocol: FrozenEvaluationProtocol, split: Split) -> list[int]:
    """Return the dataset position of the first forecast hour of each fold."""
    window = getattr(protocol.splits, split)
    offset = window.start_inclusive - protocol.dataset.start_inclusive
    first = int(offset.total_seconds() // 3600)
    return [
        first + fold * protocol.splits.fold_step_hours for fold in range(window.folds)
    ]


def tabular_forecasts(
    data: pd.DataFrame,
    origins: Sequence[int],
    protocol: FrozenEvaluationProtocol,
) -> pd.DataFrame:
    """Refit the baseline and tabular models at each origin.

    Parameters
    ----------
    data : pandas.DataFrame
        Hourly load with UTC timestamps.
    origins : sequence of int
        Positions of the first forecast hour of each fold.
    protocol : FrozenEvaluationProtocol
        Model, feature, and horizon settings.

    Returns
    -------
    pandas.DataFrame
        Forecasts without observed targets.
    """
    horizon = protocol.splits.horizon_hours
    settings = protocol.features
    clock = data[Col.TIMESTAMP].dt.tz_convert(settings.calendar_timezone)
    features = pd.concat(
        [
            build_forecast_features(data.assign(**{Col.TIMESTAMP: clock})),
            build_holiday_features(clock),
        ],
        axis=1,
    )
    target = data[Col.TARGET].astype(float)
    naive_name = str(protocol.models.daily_naive["model_name"])
    naive_period = int(protocol.models.daily_naive["seasonal_period"])
    interval_models = set(protocol.intervals.models)
    levels = (protocol.intervals.lower_quantile, protocol.intervals.upper_quantile)
    frames = []
    for fold, origin in enumerate(origins, start=1):
        timestamps = data[Col.TIMESTAMP].iloc[origin : origin + horizon]
        history = cast(
            NDArray[np.float64], target.iloc[:origin].to_numpy(dtype=np.float64)
        )
        naive = SeasonalNaiveForecaster(naive_period).fit(history).predict(horizon)
        frames.append(_forecast_frame(fold, timestamps, naive_name, naive))
        rows, positions = build_origin_features(
            features,
            target,
            training_origins(
                origin, origin, horizon, settings.training_origin_step_hours
            ),
            horizon,
        )
        future, _ = build_origin_features(features, target, [origin], horizon)
        columns = list(settings.columns)
        rows, future = rows[columns], future[columns]
        observed = target.iloc[positions].reset_index(drop=True)
        for candidate in protocol.models.tabular_candidates:
            name = candidate.model_name
            point = create_point_forecaster(name).fit(rows, observed).predict(future)
            bounds = None
            if name in interval_models:
                bounds = np.sort(
                    np.column_stack(
                        [
                            LightGBMQuantileForecaster(level)
                            .fit(rows, observed)
                            .predict(future)
                            for level in levels
                        ]
                    ),
                    axis=1,
                )
            frames.append(_forecast_frame(fold, timestamps, name, point, bounds))
    return pd.concat(frames, ignore_index=True)


def _forecast_frame(
    fold: int,
    timestamps: pd.Series,
    model: str,
    point: NDArray[np.float64],
    bounds: NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    if bounds is None:
        bounds = np.full((len(timestamps), 2), np.nan)
    return pd.DataFrame(
        {
            Col.FOLD.value: fold,
            Col.TIMESTAMP.value: timestamps.reset_index(drop=True),
            Col.MODEL.value: model,
            Col.PREDICTION.value: point,
            Col.P10.value: bounds[:, 0],
            Col.P90.value: bounds[:, 1],
        }
    )


def validate_forecasts(
    forecasts: pd.DataFrame,
    data: pd.DataFrame,
    origins: Sequence[int],
    protocol: FrozenEvaluationProtocol,
    group: str,
) -> None:
    """Require complete, finite forecasts that contain no observed target."""
    if list(forecasts.columns) != FORECAST_COLUMNS:
        raise ValueError("forecast columns are invalid")
    models = forecast_groups(protocol)[group]
    if set(forecasts[Col.MODEL]) != set(models):
        raise ValueError("forecast models do not match the protocol")
    horizon = protocol.splits.horizon_hours
    hours = data[Col.TIMESTAMP]
    expected_time = pd.concat(
        [hours.iloc[origin : origin + horizon] for origin in origins]
    ).to_list()
    expected_fold = np.repeat(np.arange(1, len(origins) + 1), horizon).tolist()
    for model in models:
        rows = forecasts.loc[forecasts[Col.MODEL] == model]
        if (
            rows[Col.TIMESTAMP].to_list() != expected_time
            or rows[Col.FOLD].to_list() != expected_fold
        ):
            raise ValueError(f"{model} forecasts do not cover the declared folds")
        if not np.isfinite(rows[Col.PREDICTION].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{model} forecasts must be finite")
        bounds = rows[[Col.P10, Col.P90]].to_numpy(dtype=np.float64)
        if model not in protocol.intervals.models:
            if not np.isnan(bounds).all():
                raise ValueError(f"{model} has undeclared intervals")
        elif not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError(f"{model} intervals are invalid")


def forecast_tabular(protocol_path: Path, split: Split) -> None:
    """Publish the baseline and tabular forecasts of one split."""
    protocol, run, identity = authorize_step(protocol_path, split, TABULAR)
    _require_packages(protocol)
    data = _load_dataset(protocol_path, protocol)
    origins = fold_origins(protocol, split)
    forecasts = tabular_forecasts(data, origins, protocol)
    validate_forecasts(forecasts, data, origins, protocol, TABULAR)
    _require_armed(protocol_path)
    _publish(run, f"{split}-{TABULAR}", identity, forecasts)


def forecast_foundation(
    protocol_path: Path,
    split: Split,
    model_name: str,
    forecaster: FoundationForecaster,
    parameters: dict[str, object],
    environment: dict[str, object],
) -> None:
    """Publish the zero-shot forecasts of one foundation model.

    Parameters
    ----------
    protocol_path : Path
        Armed protocol.
    split : {"validation", "evaluation"}
        Folds to forecast.
    model_name : str
        Protocol model name.
    forecaster : FoundationForecaster
        Loaded model adapter.
    parameters : dict
        Resolved adapter parameters.
    environment : dict
        Runtime versions and verified digests.
    """
    protocol, run, identity = authorize_step(protocol_path, split, model_name)
    model = next(
        item
        for item in protocol.models.foundation_models
        if item.model_name == model_name
    )
    expected = {
        "timesfm": model.package_version,
        "checkpoint_sha256": model.checkpoint_sha256,
        "dependency_lock_sha256": model.dependency_lock_sha256,
    }
    if model.config_sha256 is not None:
        expected["checkpoint_config_sha256"] = model.config_sha256
    if parameters != model.parameters or any(
        environment.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("foundation runtime does not match the protocol")
    data = _load_dataset(protocol_path, protocol)
    origins = fold_origins(protocol, split)
    horizon = protocol.splits.horizon_hours
    load = data[Col.TARGET].to_numpy(dtype=np.float64)
    result = forecaster.forecast(
        [
            np.asarray(load[origin - model.context_length : origin], dtype=np.float32)
            for origin in origins
        ],
        horizon,
    )
    shape = (len(origins), horizon)
    if any(values.shape != shape for values in (result.point, result.p10, result.p90)):
        raise ValueError(f"foundation forecasts must have shape {shape}")
    forecasts = pd.concat(
        [
            _forecast_frame(
                index + 1,
                data[Col.TIMESTAMP].iloc[origin : origin + horizon],
                model_name,
                result.point[index],
                np.sort(
                    np.column_stack([result.p10[index], result.p90[index]]), axis=1
                ),
            )
            for index, origin in enumerate(origins)
        ],
        ignore_index=True,
    )
    validate_forecasts(forecasts, data, origins, protocol, model_name)
    _require_armed(protocol_path)
    _publish(
        run,
        f"{split}-{model_name}",
        identity | {"environment": environment},
        forecasts,
    )


def load_forecasts(
    run: Path, split: Split, group: str, identity: dict[str, object]
) -> pd.DataFrame:
    """Load a published artifact after checking its digest and origin."""
    name = f"{split}-{group}"
    if not (run / name).exists():
        raise ValueError(f"step {name} is missing")
    receipt = _read_receipt(run, name)
    payload = _read_regular_file(run / name / FORECAST_FILE)
    if hashlib.sha256(payload).hexdigest() != receipt.get("forecasts_sha256"):
        raise ValueError(f"forecasts of step {name} were modified")
    if any(receipt.get(key) != value for key, value in identity.items()):
        raise ValueError(f"step {name} belongs to another run")
    return _parquet_from_bytes(payload)


def select_tabular(protocol_path: Path) -> str:
    """Choose the tabular model from validation errors only.

    Returns
    -------
    str
        Selected model name.
    """
    protocol, run, identity = _require_armed(protocol_path)
    if (run / SELECTION).exists():
        raise ValueError("the tabular model was already selected")
    forecasts = load_forecasts(run, "validation", TABULAR, identity)
    data = _load_dataset(protocol_path, protocol)
    origins = fold_origins(protocol, "validation")
    validate_forecasts(forecasts, data, origins, protocol, TABULAR)
    end = origins[-1] + protocol.splits.horizon_hours
    observed = data.iloc[:end].set_index(Col.TIMESTAMP)[Col.TARGET]
    errors = {}
    for candidate in protocol.models.tabular_candidates:
        rows = forecasts.loc[forecasts[Col.MODEL] == candidate.model_name]
        folds = [
            mean_absolute_error(
                cast(
                    NDArray[np.float64],
                    observed.loc[fold[Col.TIMESTAMP]].to_numpy(dtype=np.float64),
                ),
                fold[Col.PREDICTION].to_numpy(dtype=np.float64),
            )
            for _, fold in rows.groupby(Col.FOLD)
        ]
        errors[candidate.model_name] = float(np.mean(folds))
    selected = min(errors, key=lambda name: (errors[name], name))
    _publish(
        run,
        SELECTION,
        identity | {"selected_model": selected, "mean_validation_fold_mae_mw": errors},
    )
    return selected
