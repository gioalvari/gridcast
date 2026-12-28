import json
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import pytest
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from gridcast.columns import Col
from gridcast.frozen_protocol import (
    PJM_ENDPOINT,
    FrozenEvaluationProtocol,
    freeze_protocol,
    load_frozen_protocol,
    protocol_sha256,
    protocol_status,
    validate_frozen_dataset,
    validate_raw_manifest,
)
from gridcast.provenance import file_sha256

ROOT = Path(__file__).parents[1]
TRACKED_PROTOCOL = ROOT / "protocols/pjme-2025-06-v1.json"
PROTOCOL_SCHEMA = ROOT / "schemas/frozen-evaluation-protocol-v1.schema.json"
RAW_SCHEMA = ROOT / "schemas/pjm-snapshot-manifest-v1.schema.json"


def _payload() -> dict[str, object]:
    return json.loads(TRACKED_PROTOCOL.read_text(encoding="utf-8"))


def _write_protocol(tmp_path: Path, payload: dict[str, object]) -> Path:
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir(exist_ok=True)
    (schema_dir / PROTOCOL_SCHEMA.name).write_bytes(PROTOCOL_SCHEMA.read_bytes())
    protocol_dir = tmp_path / "protocols"
    protocol_dir.mkdir(exist_ok=True)
    path = protocol_dir / "protocol.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _dataset(tmp_path: Path, payload: dict[str, object]) -> Path:
    dataset = payload["dataset"]
    assert isinstance(dataset, dict)
    start = pd.Timestamp(str(dataset["start_inclusive"]))
    end = pd.Timestamp(str(dataset["end_exclusive"]))
    timestamps = pd.date_range(start=start, end=end, freq="h", inclusive="left")
    path = tmp_path / "data" / "frozen" / "dataset.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(
        {
            Col.TIMESTAMP: timestamps,
            Col.TARGET: 20_000.0 + pd.Series(range(len(timestamps)), dtype=float),
        }
    )
    data.to_parquet(path, index=False)
    dataset["path"] = "data/frozen/dataset.parquet"
    return path


def _raw_manifest(tmp_path: Path, payload: dict[str, object]) -> Path:
    dataset = payload["dataset"]
    assert isinstance(dataset, dict)
    dataset_path = tmp_path / "data" / "frozen" / "dataset.parquet"
    data = pd.read_parquet(dataset_path)
    chunk_path = tmp_path / "data" / "frozen" / "raw.json"
    records = [
        {
            "load_area": "PJME",
            "datetime_beginning_utc": timestamp.isoformat(),
            "estimated_load_hourly": float(target),
        }
        for timestamp, target in zip(data[Col.TIMESTAMP], data[Col.TARGET], strict=True)
    ]
    chunk_path.write_text(json.dumps(records), encoding="utf-8")
    digest = file_sha256(chunk_path)
    assert digest is not None
    path = tmp_path / "data" / "frozen" / "raw_manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_endpoint": "https://api.pjm.com/api/v1/hrl_load_estimated",
                "area": "PJME",
                "retrieved_at_utc": "2026-09-07T08:00:00Z",
                "license_scope": "internal-use-only",
                "api_key_recorded": False,
                "total_rows": 135_791,
                "chunks": [
                    {
                        "path": "data/frozen/raw.json",
                        "request_url": (
                            "https://api.pjm.com/api/v1/hrl_load_estimated?"
                            "load_area=PJME&fields=datetime_beginning_utc%3B"
                            "load_area%3Bestimated_load_hourly&"
                            "datetime_beginning_utc=01%2F01%2F2011+05%3A00+to+"
                            "06%2F29%2F2026+03%3A00&sort=datetime_beginning_utc&"
                            "order=asc&rowCount=140000&startRow=1"
                        ),
                        "start_inclusive": dataset["start_inclusive"],
                        "end_exclusive": dataset["end_exclusive"],
                        "rows": 135_791,
                        "sha256": digest,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    dataset["raw_manifest_path"] = "data/frozen/raw_manifest.json"
    return path


def _git_repo(tmp_path: Path, payload: dict[str, object]) -> Path:
    subprocess.run(["git", "init", "--quiet", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("data/\n", encoding="utf-8")
    protocol_path = _write_protocol(tmp_path, payload)
    subprocess.run(
        ["git", "add", ".gitignore", "protocols/protocol.json", "schemas"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=GridCast",
            "-c",
            "user.email=gridcast@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "Freeze draft",
        ],
        cwd=tmp_path,
        check=True,
    )
    return protocol_path


def test_tracked_protocol_is_valid_draft_and_non_executable() -> None:
    protocol = load_frozen_protocol(TRACKED_PROTOCOL)
    status = protocol_status(TRACKED_PROTOCOL)

    assert protocol.status == "draft"
    assert protocol.dataset.rows is None
    assert status["dataset_frozen"] is False
    assert status["model_execution_allowed"] is False
    assert status["protocol_sha256"] == protocol_sha256(TRACKED_PROTOCOL)
    expected_tracked = (
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", "protocols/pjme-2025-06-v1.json"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    assert status["protocol_tracked"] is expected_tracked
    assert status["protocol_matches_head"] is expected_tracked
    assert status["frozen_tag_matches_head"] is False


def test_freeze_protocol_records_hashes_atomically(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    protocol_path = _git_repo(tmp_path, payload)

    frozen = freeze_protocol(protocol_path, dataset_path, raw_manifest_path)
    reloaded = load_frozen_protocol(protocol_path)

    assert frozen.status == "frozen"
    assert reloaded == frozen
    assert frozen.dataset.rows == 135_791
    assert frozen.dataset.file_sha256 is not None
    assert frozen.dataset.dataframe_sha256 is not None
    assert frozen.dataset.raw_manifest_sha256 is not None
    assert frozen.dataset.retrieved_at_utc is not None
    assert frozen.freeze_receipt is not None
    assert frozen.freeze_receipt.git_commit
    draft_bytes = json.dumps(payload, indent=2).encode() + b"\n"
    assert (
        frozen.freeze_receipt.draft_protocol_sha256
        == __import__("hashlib").sha256(draft_bytes).hexdigest()
    )
    assert not protocol_path.with_suffix(".freeze.lock").exists()
    with pytest.raises(ValueError, match="only a draft"):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("columns", "columns or order"),
        ("timezone", "timezone-aware UTC"),
        ("duplicate", "unique and non-null"),
        ("unordered", "increasing"),
        ("gap", "complete hourly"),
        ("start", "start does not match"),
        ("end", "end does not match"),
        ("target", "finite positive"),
        ("string_target", "numeric dtype"),
    ],
)
def test_frozen_dataset_rejects_contract_violations(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    protocol_path = _write_protocol(tmp_path, payload)
    protocol = load_frozen_protocol(protocol_path)
    data = pd.read_parquet(dataset_path)
    if mutation == "columns":
        data = data[[Col.TARGET, Col.TIMESTAMP]]
    elif mutation == "timezone":
        data[Col.TIMESTAMP] = data[Col.TIMESTAMP].dt.tz_localize(None)
    elif mutation == "duplicate":
        data.loc[1, Col.TIMESTAMP] = data.loc[0, Col.TIMESTAMP]
    elif mutation == "unordered":
        data = pd.concat([data.iloc[[1]], data.iloc[[0]], data.iloc[2:]])
    elif mutation == "gap":
        data = data.drop(index=1).reset_index(drop=True)
    elif mutation == "start":
        data = data.iloc[1:].reset_index(drop=True)
    elif mutation == "end":
        data = data.iloc[:-1].reset_index(drop=True)
    elif mutation == "target":
        data.loc[0, Col.TARGET] = -1.0
    else:
        data[Col.TARGET] = data[Col.TARGET].astype(str)
    data.to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match=message):
        validate_frozen_dataset(dataset_path, protocol)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("features", "feature columns"),
        ("split_gap", "must be contiguous"),
        ("duration", "folds times fold step"),
        ("weekday_balance", "same fold count"),
        ("dataset_end", "evaluation boundary"),
        ("training", "training window"),
        ("draft_hash", "draft protocol"),
        ("frozen_missing", "requires row count"),
        ("timezone", "UTC-aware"),
    ],
)
def test_protocol_rejects_semantic_mutations(mutation: str, message: str) -> None:
    payload = _payload()
    if mutation == "features":
        payload["features"]["columns"] = ["bad"]  # type: ignore[index]
    elif mutation == "split_gap":
        payload["splits"]["evaluation"]["start_inclusive"] = (  # type: ignore[index]
            "2025-06-09T04:00:00Z"
        )
    elif mutation == "duration":
        payload["splits"]["validation"]["folds"] = 11  # type: ignore[index]
    elif mutation == "weekday_balance":
        payload["splits"]["validation"]["folds"] = 13  # type: ignore[index]
        payload["splits"]["validation"]["start_inclusive"] = (  # type: ignore[index]
            "2025-02-18T04:00:00Z"
        )
    elif mutation == "dataset_end":
        payload["dataset"]["end_exclusive"] = "2026-05-25T04:00:00Z"  # type: ignore[index]
    elif mutation == "training":
        payload["dataset"]["start_inclusive"] = "2024-01-01T00:00:00Z"  # type: ignore[index]
    elif mutation == "draft_hash":
        payload["dataset"]["file_sha256"] = "a" * 64  # type: ignore[index]
    elif mutation == "frozen_missing":
        payload["status"] = "frozen"
    else:
        payload["dataset"]["start_inclusive"] = "2020-03-11T04:00:00"  # type: ignore[index]

    with pytest.raises(ValidationError, match=message):
        FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))


def test_freeze_requires_declared_dataset_path(tmp_path: Path) -> None:
    payload = deepcopy(_payload())
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    payload["dataset"]["path"] = "different.parquet"  # type: ignore[index]
    protocol_path = _git_repo(tmp_path, payload)

    with pytest.raises(
        (FileNotFoundError, ValueError), match="path does not match|No such file"
    ):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


def test_protocol_status_reports_git_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gridcast.frozen_protocol._git_success", lambda _: True)
    outputs = iter(["abc", "abc", None])
    monkeypatch.setattr("gridcast.frozen_protocol._git_output", lambda _: next(outputs))

    status = protocol_status(TRACKED_PROTOCOL)

    assert status["protocol_tracked"] is True
    assert status["protocol_matches_head"] is True
    assert status["frozen_tag_matches_head"] is True
    assert status["worktree_clean"] is True


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("area", "PJME|area does not match"),
        ("license", "license scope"),
        ("start", "does not start"),
        ("end", "does not end"),
        ("rows", "row total"),
        ("credential", "unapproved parameter"),
        ("digest", "chunk digest"),
    ],
)
def test_raw_manifest_rejects_contract_violations(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    payload = _payload()
    _dataset(tmp_path, payload)
    manifest_path = _raw_manifest(tmp_path, payload)
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "area":
        manifest["area"] = "OTHER"
    elif mutation == "license":
        manifest["license_scope"] = "redistribution-approved"
    elif mutation == "start":
        manifest["chunks"][0]["start_inclusive"] = "2020-03-01T04:00:00Z"
    elif mutation == "end":
        manifest["chunks"][0]["end_exclusive"] = "2026-05-01T04:00:00Z"
    elif mutation == "rows":
        manifest["total_rows"] = 1
    elif mutation == "credential":
        manifest["chunks"][0]["request_url"] += "&api_key=secret"
    else:
        manifest["chunks"][0]["sha256"] = "a" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises((ValueError, ValidationError), match=message):
        validate_raw_manifest(manifest_path, protocol, tmp_path)


def test_freeze_rejects_raw_lineage_mismatch(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    protocol_path = _git_repo(tmp_path, payload)
    data = pd.read_parquet(dataset_path)
    data.loc[0, Col.TARGET] += 1.0
    data.to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match="does not match canonical raw"):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


def test_frozen_dataset_rejects_positive_infinity(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
    data = pd.read_parquet(dataset_path)
    data.loc[0, Col.TARGET] = float("inf")
    data.to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match="finite positive"):
        validate_frozen_dataset(dataset_path, protocol)


def test_freeze_rejects_existing_lock(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    protocol_path = _git_repo(tmp_path, payload)
    protocol_path.with_suffix(".freeze.lock").write_text("locked", encoding="utf-8")

    with pytest.raises(ValueError, match="already in progress"):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


def test_freeze_cleans_lock_after_git_guard_failure(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    protocol_path = _git_repo(tmp_path, payload)
    (tmp_path / "untracked.txt").write_text("dirty", encoding="utf-8")

    with pytest.raises(ValueError, match="worktree must be clean"):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)

    assert not protocol_path.with_suffix(".freeze.lock").exists()


def test_freeze_accepts_repository_relative_input_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    _dataset(tmp_path, payload)
    _raw_manifest(tmp_path, payload)
    _git_repo(tmp_path, payload)
    monkeypatch.chdir(tmp_path)

    frozen = freeze_protocol(
        Path("protocols/protocol.json"),
        Path("data/frozen/dataset.parquet"),
        Path("data/frozen/raw_manifest.json"),
    )

    assert frozen.status == "frozen"


def test_freeze_rejects_symlinked_dataset(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    protocol_path = _git_repo(tmp_path, payload)
    target = dataset_path.with_name("actual.parquet")
    dataset_path.replace(target)
    dataset_path.symlink_to(target)

    with pytest.raises(ValueError, match="non-symlink"):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


@pytest.mark.parametrize("mutation", ["modified", "untracked", "dirty"])
def test_freeze_requires_committed_clean_protocol(
    tmp_path: Path,
    mutation: str,
) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    protocol_path = _git_repo(tmp_path, payload)
    if mutation == "modified":
        protocol_path.write_text(protocol_path.read_text() + "\n", encoding="utf-8")
    elif mutation == "untracked":
        subprocess.run(
            ["git", "rm", "--cached", "protocols/protocol.json"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
    else:
        (tmp_path / "untracked.txt").write_text("dirty", encoding="utf-8")

    with pytest.raises(
        ValueError, match="tracked|committed HEAD|worktree must be clean"
    ):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


@pytest.mark.parametrize("declared", ["../escape.parquet", "/tmp/escape.parquet"])
def test_freeze_rejects_unsafe_declared_paths(
    tmp_path: Path,
    declared: str,
) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    raw_manifest_path = _raw_manifest(tmp_path, payload)
    payload["dataset"]["path"] = declared  # type: ignore[index]
    protocol_path = _git_repo(tmp_path, payload)

    with pytest.raises(ValueError, match="repository-relative"):
        freeze_protocol(protocol_path, dataset_path, raw_manifest_path)


def test_json_schemas_accept_tracked_protocol_and_raw_manifest(tmp_path: Path) -> None:
    protocol_payload = _payload()
    _dataset(tmp_path, protocol_payload)
    raw_path = _raw_manifest(tmp_path, protocol_payload)
    protocol_schema = json.loads(PROTOCOL_SCHEMA.read_text(encoding="utf-8"))
    raw_schema = json.loads(RAW_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(protocol_schema, format_checker=FormatChecker()).validate(
        protocol_payload
    )
    Draft202012Validator(raw_schema, format_checker=FormatChecker()).validate(
        json.loads(raw_path.read_text(encoding="utf-8"))
    )
    FrozenEvaluationProtocol.model_validate_json(json.dumps(protocol_payload))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("fractional_time", "align to UTC hours"),
        ("wrong_rows", "row count"),
        ("tabular_parameters", "tabular model parameters"),
        ("foundation_lock", "foundation model contract"),
        ("wrong_tag", "Git tag"),
    ],
)
def test_protocol_rejects_frozen_identity_mutations(
    mutation: str,
    message: str,
) -> None:
    payload = _payload()
    if mutation == "fractional_time":
        payload["splits"]["validation"]["start_inclusive"] = (  # type: ignore[index]
            "2025-03-10T04:30:00Z"
        )
    elif mutation == "wrong_rows":
        payload["status"] = "frozen"
        dataset = payload["dataset"]  # type: ignore[assignment]
        dataset["rows"] = 1  # type: ignore[index]
        dataset["file_sha256"] = "a" * 64  # type: ignore[index]
        dataset["dataframe_sha256"] = "b" * 64  # type: ignore[index]
        dataset["raw_manifest_sha256"] = "c" * 64  # type: ignore[index]
        dataset["retrieved_at_utc"] = "2026-09-08T00:00:00Z"  # type: ignore[index]
        payload["freeze_receipt"] = {
            "draft_protocol_sha256": "d" * 64,
            "git_commit": "e" * 40,
            "frozen_at_utc": "2026-09-08T00:00:00Z",
        }
    elif mutation == "tabular_parameters":
        payload["models"]["tabular_candidates"][0]["parameters"][  # type: ignore[index]
            "n_estimators"
        ] = 301
    elif mutation == "foundation_lock":
        payload["models"]["foundation_models"][0][  # type: ignore[index]
            "dependency_lock_sha256"
        ] = "d" * 64
    else:
        payload["execution"]["frozen_git_tag"] = "wrong"  # type: ignore[index]

    with pytest.raises(ValidationError, match=message):
        FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("parameter", ["api_key", "apikey", "subscription_key"])
def test_request_url_rejects_encoded_or_unknown_credentials(
    tmp_path: Path,
    parameter: str,
) -> None:
    payload = _payload()
    _dataset(tmp_path, payload)
    manifest_path = _raw_manifest(tmp_path, payload)
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["chunks"][0]["request_url"] += f"&{parameter}=secret"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="unapproved parameter"):
        validate_raw_manifest(manifest_path, protocol, tmp_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("row_count", "smaller than chunk rows"),
        ("start_row", "must equal one"),
        ("date_filter", "does not match chunk interval"),
        ("fields", "fields are invalid"),
    ],
)
def test_raw_request_must_match_declared_chunk(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    payload = _payload()
    _dataset(tmp_path, payload)
    manifest_path = _raw_manifest(tmp_path, payload)
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url = manifest["chunks"][0]["request_url"]
    if mutation == "row_count":
        url = url.replace("rowCount=140000", "rowCount=50000")
    elif mutation == "start_row":
        url = url.replace("startRow=1", "startRow=2")
    elif mutation == "date_filter":
        url = url.replace("01%2F01%2F2011", "01%2F02%2F2011")
    else:
        url = url.replace("load_area%3B", "")
    manifest["chunks"][0]["request_url"] = url
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_raw_manifest(manifest_path, protocol, tmp_path)


def test_freeze_rejects_future_retrieval_timestamp(tmp_path: Path) -> None:
    payload = _payload()
    dataset_path = _dataset(tmp_path, payload)
    manifest_path = _raw_manifest(tmp_path, payload)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["retrieved_at_utc"] = "2999-01-01T00:00:00Z"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    protocol_path = _git_repo(tmp_path, payload)

    with pytest.raises(ValueError, match="cannot be in the future"):
        freeze_protocol(protocol_path, dataset_path, manifest_path)


def test_raw_payload_must_match_pjme_schema(tmp_path: Path) -> None:
    payload = _payload()
    _dataset(tmp_path, payload)
    manifest_path = _raw_manifest(tmp_path, payload)
    protocol = FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_path = tmp_path / "data" / "frozen" / "raw.json"
    records = json.loads(raw_path.read_text(encoding="utf-8"))
    records[0]["load_area"] = "OTHER"
    raw_path.write_text(json.dumps(records), encoding="utf-8")
    digest = file_sha256(raw_path)
    assert digest is not None
    manifest["chunks"][0]["sha256"] = digest
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="non-PJME"):
        validate_raw_manifest(manifest_path, protocol, tmp_path)


def _small_snapshot(
    tmp_path: Path,
) -> tuple[FrozenEvaluationProtocol, dict[str, Any], list[list[dict[str, object]]]]:
    """Build a two-chunk, four-hour snapshot for fast provenance checks."""
    protocol = load_frozen_protocol(TRACKED_PROTOCOL)
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    protocol = protocol.model_copy(
        update={
            "dataset": protocol.dataset.model_copy(
                update={
                    "start_inclusive": start.to_pydatetime(),
                    "end_exclusive": (start + pd.Timedelta(hours=4)).to_pydatetime(),
                }
            )
        }
    )
    (tmp_path / "data" / "frozen").mkdir(parents=True)
    chunks = []
    payloads = []
    for index in range(2):
        chunk_start = start + pd.Timedelta(hours=2 * index)
        last_hour = chunk_start + pd.Timedelta(hours=1)
        query = urlencode(
            {
                "load_area": "PJME",
                "datetime_beginning_utc": (
                    f"{chunk_start:%m/%d/%Y %H:%M} to {last_hour:%m/%d/%Y %H:%M}"
                ),
                "rowCount": 2,
                "startRow": 1,
            }
        )
        chunks.append(
            {
                "path": f"data/frozen/raw-{index}.json",
                "request_url": f"{PJM_ENDPOINT}?{query}",
                "start_inclusive": chunk_start.isoformat(),
                "end_exclusive": (chunk_start + pd.Timedelta(hours=2)).isoformat(),
                "rows": 2,
            }
        )
        payloads.append(
            [
                {
                    "load_area": "PJME",
                    "datetime_beginning_utc": timestamp.isoformat(),
                    "estimated_load_hourly": 20_000.0,
                }
                for timestamp in (chunk_start, last_hour)
            ]
        )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source_endpoint": PJM_ENDPOINT,
        "area": "PJME",
        "retrieved_at_utc": "2026-09-07T08:00:00Z",
        "license_scope": "internal-use-only",
        "api_key_recorded": False,
        "total_rows": 4,
        "chunks": chunks,
    }
    return protocol, manifest, payloads


def _write_small_snapshot(
    tmp_path: Path, manifest: dict[str, Any], payloads: list[Any]
) -> Path:
    for chunk, payload in zip(manifest["chunks"], payloads, strict=True):
        raw_path = tmp_path / chunk["path"]
        raw_path.write_text(json.dumps(payload), encoding="utf-8")
        chunk["sha256"] = file_sha256(raw_path)
    path = tmp_path / "data" / "frozen" / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_multi_chunk_manifest_is_combined_in_time_order(tmp_path: Path) -> None:
    protocol, manifest, payloads = _small_snapshot(tmp_path)
    manifest["chunks"].reverse()
    path = _write_small_snapshot(tmp_path, manifest, payloads[::-1])

    _, data, manifest_bytes = validate_raw_manifest(path, protocol, tmp_path)

    assert len(data) == 4
    assert data[Col.TIMESTAMP].is_monotonic_increasing
    assert manifest_bytes == path.read_bytes()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("naive_retrieval", "retrieval timestamp must be UTC-aware"),
        ("early_retrieval", "must not precede"),
        ("naive_chunk", "chunk timestamps must be UTC-aware"),
        ("chunk_gap", "must be contiguous"),
        ("not_a_list", "JSON list"),
        ("not_records", "record objects"),
        ("missing_record", "row count does not match its payload"),
        ("wrong_rows", "do not match its hourly interval"),
        ("payload_start", "payload start"),
        ("payload_end", "payload end"),
        ("outside_root", "under data/frozen"),
    ],
)
def test_raw_chunks_reject_inconsistent_provenance(
    tmp_path: Path, mutation: str, message: str
) -> None:
    protocol, manifest, original = _small_snapshot(tmp_path)
    payloads: list[Any] = list(original)
    second = manifest["chunks"][1]
    if mutation == "naive_retrieval":
        manifest["retrieved_at_utc"] = "2026-09-07T08:00:00"
    elif mutation == "early_retrieval":
        manifest["retrieved_at_utc"] = "2026-01-01T03:00:00Z"
    elif mutation == "naive_chunk":
        second["start_inclusive"] = "2026-01-01T02:00:00"
    elif mutation == "chunk_gap":
        second["start_inclusive"] = "2026-01-01T03:00:00Z"
    elif mutation == "not_a_list":
        payloads[0] = {"items": payloads[0]}
    elif mutation == "not_records":
        payloads[0] = [1, 2]
    elif mutation == "missing_record":
        payloads[0] = payloads[0][:1]
    elif mutation == "wrong_rows":
        payloads[0] = payloads[0][:1]
        manifest["chunks"][0]["rows"] = 1
    elif mutation == "payload_start":
        payloads[0][0]["datetime_beginning_utc"] = "2025-12-31T23:00:00Z"
    elif mutation == "payload_end":
        payloads[0][1]["datetime_beginning_utc"] = "2026-01-01T02:00:00Z"
    else:
        second["path"] = "raw-outside.json"
    path = _write_small_snapshot(tmp_path, manifest, payloads)

    with pytest.raises(ValueError, match=message):
        validate_raw_manifest(path, protocol, tmp_path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("load_area=PJME", "load_area=OTHER", "load_area=PJME"),
        ("&startRow=1", "&startRow=1&startRow=1", "duplicate parameters"),
        ("&startRow=1", "&startRow=1#fragment", "official PJM endpoint"),
        ("&startRow=1", "&startRow=1&sort=load_area", "sort must use"),
        ("&startRow=1", "&startRow=1&order=desc", "must be ascending"),
        ("&startRow=1", "&startRow=1&download=false", "download must be true"),
        ("&startRow=1", "", "startRow must be numeric"),
        ("rowCount=2", "rowCount=many", "rowCount must be numeric"),
        ("&rowCount=2", "", "rowCount must be numeric"),
        ("datetime_beginning_utc=", "datetime_beginning_utc=x", "filter is invalid"),
    ],
)
def test_request_url_rejects_unsafe_queries(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    protocol, manifest, payloads = _small_snapshot(tmp_path)
    chunk = manifest["chunks"][0]
    assert old in chunk["request_url"]
    chunk["request_url"] = chunk["request_url"].replace(old, new)
    path = _write_small_snapshot(tmp_path, manifest, payloads)

    with pytest.raises(ValueError, match=message):
        validate_raw_manifest(path, protocol, tmp_path)


def test_tracked_protocol_balances_start_weekdays() -> None:
    splits = load_frozen_protocol(TRACKED_PROTOCOL).splits

    for split in (splits.validation, splits.evaluation):
        starts = pd.date_range(
            split.start_inclusive,
            periods=split.folds,
            freq=f"{splits.fold_step_hours}h",
        )
        counts = starts.dayofweek.value_counts()
        assert len(counts) == 7 and counts.nunique() == 1
        assert starts[-1] + pd.Timedelta(hours=192) == split.end_exclusive


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("intervals", "calibration_window", "validation_only"),
        ("intervals", "nominal_coverage", 0.9),
        ("official_forecast", "vintage", "latest_available"),
        ("official_forecast", "forecast_area", "RTO"),
        ("features", "calendar_timezone", "UTC"),
    ],
)
def test_protocol_rejects_changed_evaluation_rules(
    section: str, field: str, value: object
) -> None:
    payload = _payload()
    payload[section][field] = value  # type: ignore[index]
    schema = json.loads(PROTOCOL_SCHEMA.read_text(encoding="utf-8"))

    with pytest.raises(ValidationError):
        FrozenEvaluationProtocol.model_validate_json(json.dumps(payload))
    assert not Draft202012Validator(schema).is_valid(payload)
