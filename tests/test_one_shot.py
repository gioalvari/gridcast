"""Tests for gated one-shot execution, using synthetic load only."""

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast import cli, one_shot
from gridcast.columns import Col
from gridcast.foundation import FoundationForecast
from gridcast.frozen_protocol import (
    FrozenEvaluationProtocol,
    load_frozen_protocol,
    protocol_sha256,
)
from gridcast.models import LightGBMLoadForecaster
from gridcast.one_shot import (
    FORECAST_COLUMNS,
    SPLITS,
    TABULAR,
    arm_protocol,
    fold_origins,
    forecast_foundation,
    forecast_groups,
    forecast_tabular,
    load_forecasts,
    run_directory,
    run_state,
    select_tabular,
    tabular_forecasts,
    validate_forecasts,
)
from gridcast.provenance import dataframe_sha256

ROOT = Path(__file__).parents[1]
NAME = "pjme-2025-06-v1.json"


def _draft() -> dict[str, object]:
    payload = json.loads((ROOT / "protocols" / NAME).read_text(encoding="utf-8"))
    payload["status"] = "draft"
    payload["freeze_receipt"] = None
    for key in (
        "rows",
        "file_sha256",
        "dataframe_sha256",
        "raw_manifest_sha256",
        "retrieved_at_utc",
    ):
        payload["dataset"][key] = None
    return payload


def _load(rows: int, start: str = "2011-01-01T05:00Z") -> pd.DataFrame:
    hours = np.arange(rows)
    noise = np.random.default_rng(7).normal(0, 300, rows)
    return pd.DataFrame(
        {
            Col.TIMESTAMP: pd.date_range(start, periods=rows, freq="h"),
            Col.TARGET: 30_000 + 5_000 * np.sin(2 * np.pi * hours / 24) + noise,
        }
    )


def _git(root: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(root), *identity, *arguments], check=True)


def _commit(root: Path, message: str) -> None:
    _git(root, "add", ".")
    _git(root, "commit", "-qm", message)


@pytest.fixture
def frozen(tmp_path: Path) -> Path:
    """Create a tagged repository with a synthetic frozen protocol."""
    shutil.copytree(ROOT / "schemas", tmp_path / "schemas")
    (tmp_path / "protocols").mkdir()
    payload = _draft()
    dataset = payload["dataset"]
    assert isinstance(dataset, dict)
    data = _load(135_791)
    data_path = tmp_path / dataset["path"]
    data_path.parent.mkdir(parents=True)
    data.to_parquet(data_path, index=False)
    manifest_path = tmp_path / dataset["raw_manifest_path"]
    manifest_path.write_text("{}", encoding="utf-8")
    dataset.update(
        rows=len(data),
        file_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        dataframe_sha256=dataframe_sha256(pd.read_parquet(data_path)),
        raw_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        retrieved_at_utc=datetime(2026, 7, 1, tzinfo=UTC).isoformat(),
    )
    payload["status"] = "frozen"
    payload["freeze_receipt"] = {
        "draft_protocol_sha256": "a" * 64,
        "git_commit": "b" * 40,
        "frozen_at_utc": datetime(2026, 7, 2, tzinfo=UTC).isoformat(),
    }
    path = tmp_path / "protocols" / NAME
    path.write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / ".gitignore").write_text("data/\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, "frozen")
    _git(tmp_path, "tag", "one-shot/pjme-2025-06-v1-frozen")
    return path


def _stub_tabular(
    data: pd.DataFrame, origins: list[int], protocol: FrozenEvaluationProtocol
) -> pd.DataFrame:
    """Forecast the truth plus a fixed error, so CatBoost must be selected."""
    errors = {"seasonal_naive_24h": 900.0, "lightgbm": 200.0, "catboost": 100.0}
    frames = []
    for fold, origin in enumerate(origins, start=1):
        rows = data.iloc[origin : origin + 168].reset_index(drop=True)
        for model, error in errors.items():
            point = rows[Col.TARGET] + error
            has_interval = model in protocol.intervals.models
            frames.append(
                pd.DataFrame(
                    {
                        Col.FOLD.value: fold,
                        Col.TIMESTAMP.value: rows[Col.TIMESTAMP],
                        Col.MODEL.value: model,
                        Col.PREDICTION.value: point,
                        Col.P10.value: point - 1 if has_interval else np.nan,
                        Col.P90.value: point + 1 if has_interval else np.nan,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace slow tabular fits and the optional CatBoost check."""
    monkeypatch.setattr(one_shot, "tabular_forecasts", _stub_tabular)
    monkeypatch.setattr(one_shot, "_require_packages", lambda _: None)


class _Foundation:
    """Zero-shot stand-in that repeats the last observed load."""

    def forecast(self, inputs: list[np.ndarray], horizon: int) -> FoundationForecast:
        assert all(len(values) == 1024 for values in inputs)
        point = np.repeat([[float(values[-1])] for values in inputs], horizon, axis=1)
        return FoundationForecast(point, point - 1, point, point + 1)


def _runtime(path: Path, name: str) -> tuple[dict[str, object], dict[str, object]]:
    model = next(
        item
        for item in load_frozen_protocol(path).models.foundation_models
        if item.model_name == name
    )
    environment: dict[str, object] = {
        "timesfm": model.package_version,
        "checkpoint_sha256": model.checkpoint_sha256,
        "checkpoint_config_sha256": model.config_sha256,
        "dependency_lock_sha256": model.dependency_lock_sha256,
    }
    return dict(model.parameters), environment


def test_full_sequence_reaches_ready_to_score(frozen: Path, stubbed: None) -> None:
    protocol = load_frozen_protocol(frozen)
    assert run_state(frozen) == "frozen"
    arm_protocol(frozen, protocol_sha256(frozen))
    assert run_state(frozen) == "armed"
    with pytest.raises(ValueError, match="already has a run"):
        arm_protocol(frozen, protocol_sha256(frozen))
    with pytest.raises(ValueError, match="require the validation selection"):
        forecast_tabular(frozen, "evaluation")
    with pytest.raises(ValueError, match="validation-tabular is missing"):
        select_tabular(frozen)

    forecast_tabular(frozen, "validation")
    assert select_tabular(frozen) == "catboost"
    assert run_state(frozen) == "selected"
    with pytest.raises(ValueError, match="already selected"):
        select_tabular(frozen)
    forecast_tabular(frozen, "evaluation")
    assert run_state(frozen) == "forecasting"
    with pytest.raises(ValueError, match="already exists"):
        forecast_tabular(frozen, "evaluation")
    for model in protocol.models.foundation_models:
        for split in SPLITS:
            forecast_foundation(
                frozen,
                split,
                model.model_name,
                _Foundation(),
                *_runtime(frozen, model.model_name),
            )
    assert run_state(frozen) == "ready_to_score"

    run = run_directory(frozen, protocol)
    assert len(list(run.iterdir())) == 8
    receipt = json.loads((run / "armed" / "receipt.json").read_text(encoding="utf-8"))
    identity = {key: receipt[key] for key in ("protocol_sha256", "git_commit")}
    for group in forecast_groups(protocol):
        forecasts = load_forecasts(run, "evaluation", group, identity)
        assert list(forecasts.columns) == FORECAST_COLUMNS
        text = (run / f"evaluation-{group}" / "receipt.json").read_text("utf-8")
        assert "mae" not in text


def test_changes_after_arming_stop_the_run(frozen: Path, stubbed: None) -> None:
    root = frozen.parents[1]
    arm_protocol(frozen, protocol_sha256(frozen))
    (root / "note.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="clean worktree"):
        forecast_tabular(frozen, "validation")
    _commit(root, "change")
    with pytest.raises(ValueError, match="must point to HEAD"):
        forecast_tabular(frozen, "validation")
    _git(root, "tag", "-f", "one-shot/pjme-2025-06-v1-frozen")
    with pytest.raises(ValueError, match="changed after arming"):
        forecast_tabular(frozen, "validation")


def test_arm_requires_confirmation_and_frozen_inputs(
    frozen: Path, stubbed: None
) -> None:
    root = frozen.parents[1]
    protocol = load_frozen_protocol(frozen)
    with pytest.raises(ValueError, match="does not match the protocol"):
        arm_protocol(frozen, "c" * 64)
    with pytest.raises(ValueError, match="armed first"):
        forecast_tabular(frozen, "validation")
    data_path = root / protocol.dataset.path
    original = data_path.read_bytes()
    data_path.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="frozen file digest"):
        arm_protocol(frozen, protocol_sha256(frozen))
    data_path.write_bytes(original)
    (root / protocol.dataset.raw_manifest_path).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="raw manifest"):
        arm_protocol(frozen, protocol_sha256(frozen))
    assert run_state(frozen) == "frozen"


def test_draft_cannot_be_armed(frozen: Path) -> None:
    frozen.write_text(json.dumps(_draft()), encoding="utf-8")

    with pytest.raises(ValueError, match="must be frozen"):
        arm_protocol(frozen, protocol_sha256(frozen))


def test_failed_step_publishes_nothing(
    frozen: Path, stubbed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm_protocol(frozen, protocol_sha256(frozen))
    monkeypatch.setattr(
        one_shot, "tabular_forecasts", lambda *args: _stub_tabular(*args).iloc[:-1]
    )
    with pytest.raises(ValueError, match="declared folds"):
        forecast_tabular(frozen, "validation")

    run = run_directory(frozen, load_frozen_protocol(frozen))
    assert [item.name for item in run.iterdir()] == ["armed"]


def test_modified_forecasts_are_rejected(frozen: Path, stubbed: None) -> None:
    arm_protocol(frozen, protocol_sha256(frozen))
    forecast_tabular(frozen, "validation")
    run = run_directory(frozen, load_frozen_protocol(frozen))
    with (run / "validation-tabular" / "forecasts.parquet").open("ab") as file:
        file.write(b"x")

    with pytest.raises(ValueError, match="were modified"):
        select_tabular(frozen)


@pytest.mark.parametrize("mutation", ["parameters", "checkpoint_sha256", "timesfm"])
def test_foundation_runtime_must_match(
    mutation: str, frozen: Path, stubbed: None
) -> None:
    arm_protocol(frozen, protocol_sha256(frozen))
    name = "timesfm_3_0_zero_shot"
    parameters, environment = _runtime(frozen, name)
    if mutation == "parameters":
        parameters["per_core_batch_size"] = 2
    else:
        environment[mutation] = "other"

    with pytest.raises(ValueError, match="runtime does not match"):
        forecast_foundation(
            frozen, "validation", name, _Foundation(), parameters, environment
        )


def test_fold_origins_match_declared_dates() -> None:
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(_draft()))
    start = pd.Timestamp(protocol.dataset.start_inclusive)
    validation = fold_origins(protocol, "validation")
    evaluation = fold_origins(protocol, "evaluation")

    assert (len(validation), len(evaluation)) == (14, 49)
    assert start + pd.Timedelta(hours=validation[0]) == pd.Timestamp("2025-02-10T04Z")
    assert start + pd.Timedelta(hours=evaluation[0]) == pd.Timestamp("2025-06-02T04Z")
    assert evaluation[-1] + 192 == 135_791


def test_tabular_forecasts_ignore_load_after_the_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        one_shot,
        "create_point_forecaster",
        lambda _: LightGBMLoadForecaster(n_estimators=10),
    )
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(_draft()))
    data = _load(2_400)
    origins = [2_000, 2_192]
    forecasts = tabular_forecasts(data, origins, protocol)
    changed = data.copy()
    changed.loc[changed.index >= origins[0], Col.TARGET] *= 3

    validate_forecasts(forecasts, data, origins, protocol, TABULAR)
    again = tabular_forecasts(changed, origins, protocol)
    first, second = (frame.loc[frame[Col.FOLD] == 1] for frame in (forecasts, again))
    pd.testing.assert_frame_equal(first, second)
    assert not forecasts.equals(again)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("target", "columns"),
        ("model", "models"),
        ("nan", "finite"),
        ("bounds", "intervals are invalid"),
        ("undeclared", "undeclared intervals"),
    ],
)
def test_forecast_validation(mutation: str, message: str) -> None:
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(_draft()))
    data = _load(1_000)
    forecasts = _stub_tabular(data, [500], protocol)
    lightgbm = forecasts[Col.MODEL] == "lightgbm"
    if mutation == "target":
        forecasts[Col.TARGET.value] = 1.0
    elif mutation == "model":
        forecasts = forecasts.loc[~lightgbm]
    elif mutation == "nan":
        forecasts.loc[lightgbm, Col.PREDICTION] = np.nan
    elif mutation == "bounds":
        forecasts.loc[lightgbm, Col.P10] = 1e9
    else:
        forecasts.loc[~lightgbm, [Col.P10, Col.P90]] = 1.0

    with pytest.raises(ValueError, match=message):
        validate_forecasts(forecasts, data, [500], protocol, TABULAR)


def test_cli_runs_each_step(
    frozen: Path, stubbed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(command: str, *extra: str) -> None:
        arguments = ["gridcast", "one-shot", command, "--protocol", str(frozen)]
        monkeypatch.setattr("sys.argv", [*arguments, *extra])
        cli.main()

    run("arm", "--confirm-sha256", protocol_sha256(frozen))
    run("forecast", "--split", "validation")
    run("select")
    run("status")

    assert run_state(frozen) == "selected"
