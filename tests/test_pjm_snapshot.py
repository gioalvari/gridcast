"""Tests for the PJM snapshot download, using simulated responses only."""

import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pandas as pd
import pytest

from gridcast import cli
from gridcast.frozen_protocol import (
    freeze_protocol,
    load_frozen_protocol,
    validate_frozen_dataset,
)
from gridcast.pjm_snapshot import (
    PJM_KEY_HEADER,
    PJMSnapshotClient,
    SnapshotChunk,
    api_key_from_environment,
    check_chunk,
    check_snapshot_access,
    download_snapshot,
    snapshot_chunks,
)

ROOT = Path(__file__).parents[1]
KEY = "test-key-value"
CHUNK = SnapshotChunk(
    datetime(2011, 1, 1, 5, tzinfo=UTC), datetime(2011, 1, 1, 9, tzinfo=UTC)
)


def _records(start: str, end: str) -> list[dict[str, object]]:
    hours = pd.date_range(start, end, freq="h")
    return [
        {
            "datetime_beginning_utc": f"{hour:%Y-%m-%dT%H:%M:%S}",
            "load_area": "PJME",
            "estimated_load_hourly": 30_000.0 + hour.hour,
        }
        for hour in hours
    ]


def _simulated_pjm(request: httpx.Request) -> httpx.Response:
    assert request.headers[PJM_KEY_HEADER] == KEY
    assert KEY not in str(request.url)
    query = parse_qs(urlparse(str(request.url)).query)
    start, end = query["datetime_beginning_utc"][0].split(" to ")
    return httpx.Response(200, json=_records(start, end))


def _client(handler: httpx.MockTransport | None = None) -> PJMSnapshotClient:
    transport = handler or httpx.MockTransport(_simulated_pjm)
    return PJMSnapshotClient(KEY, httpx.Client(transport=transport), lambda _: None)


def _git(root: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(root), *identity, *arguments], check=True)


@pytest.fixture
def protocol_path(tmp_path: Path) -> Path:
    """Create a clean repository containing the committed draft protocol."""
    shutil.copytree(ROOT / "schemas", tmp_path / "schemas")
    (tmp_path / "protocols").mkdir()
    path = tmp_path / "protocols" / "pjme-2025-06-v1.json"
    payload = json.loads((ROOT / "protocols" / path.name).read_text(encoding="utf-8"))
    if payload["status"] != "draft":
        pytest.skip("tracked protocol is already frozen")
    path.write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / ".gitignore").write_text("data/\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "draft")
    return path


def test_chunks_follow_calendar_years() -> None:
    chunks = snapshot_chunks(
        datetime(2011, 1, 1, 5, tzinfo=UTC), datetime(2013, 6, 1, tzinfo=UTC)
    )

    assert [chunk.start.year for chunk in chunks] == [2011, 2012, 2013]
    assert [chunk.rows for chunk in chunks] == [8755, 8784, 3624]
    with pytest.raises(ValueError, match="positive"):
        snapshot_chunks(CHUNK.end, CHUNK.start)


def test_download_is_accepted_by_freeze(protocol_path: Path) -> None:
    root = protocol_path.parents[1]
    protocol = load_frozen_protocol(protocol_path)

    assert download_snapshot(protocol_path, _client()) == 135_791

    dataset = root / protocol.dataset.path
    manifest = root / protocol.dataset.raw_manifest_path
    assert len(validate_frozen_dataset(dataset, protocol)) == 135_791
    assert KEY not in manifest.read_text(encoding="utf-8")
    assert not list(dataset.parent.glob(".download-*"))
    assert freeze_protocol(protocol_path, dataset, manifest).status == "frozen"
    with pytest.raises(ValueError, match="only a draft"):
        download_snapshot(protocol_path, _client())


def test_failed_download_publishes_nothing(protocol_path: Path) -> None:
    def incomplete(request: httpx.Request) -> httpx.Response:
        response = _simulated_pjm(request)
        records = response.json()
        return httpx.Response(
            200, json=records[1:] if "2015" in str(request.url) else records
        )

    with pytest.raises(ValueError, match="1 missing hours"):
        download_snapshot(protocol_path, _client(httpx.MockTransport(incomplete)))

    assert not list((protocol_path.parents[1] / "data" / "frozen").iterdir())


def test_download_never_replaces_files(protocol_path: Path) -> None:
    existing = protocol_path.parents[1] / "data" / "frozen" / "pjme_raw_2014.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="already exist"):
        download_snapshot(protocol_path, _client())

    assert existing.read_text(encoding="utf-8") == "keep"


def test_download_requires_committed_protocol(protocol_path: Path) -> None:
    with protocol_path.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(ValueError, match="must be committed"):
        download_snapshot(protocol_path, _client())


def test_access_check_requests_only_first_year(protocol_path: Path) -> None:
    urls: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return _simulated_pjm(request)

    client = _client(httpx.MockTransport(record))

    assert check_snapshot_access(protocol_path, client) == 8755
    assert len(urls) == 1
    assert "2011" in urls[0]
    assert not (protocol_path.parents[1] / "data").exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", r"1 missing hours \(2011-01-01T06:00Z\)"),
        ("duplicated", "1 duplicated hours"),
        ("unexpected", "1 unexpected hours"),
        ("null", "1 invalid hours"),
        ("negative", "1 invalid hours"),
        ("timestamp", "invalid timestamps"),
        ("order", "chronological"),
        ("empty", "no PJME rows"),
        ("object", "JSON list"),
        ("area", "non-PJME"),
    ],
)
def test_chunk_rejects_bad_data(mutation: str, message: str) -> None:
    records = _records("2011-01-01 05:00", "2011-01-01 08:00")
    payload: object = records
    if mutation == "missing":
        records.pop(1)
    elif mutation == "duplicated":
        records.append(records[-1])
    elif mutation == "unexpected":
        records.extend(_records("2011-01-01 09:00", "2011-01-01 09:00"))
    elif mutation == "null":
        records[1]["estimated_load_hourly"] = None
    elif mutation == "negative":
        records[1]["estimated_load_hourly"] = -1.0
    elif mutation == "timestamp":
        records[1]["datetime_beginning_utc"] = "unknown"
    elif mutation == "order":
        records.reverse()
    elif mutation == "empty":
        records.clear()
    elif mutation == "object":
        payload = {"items": records}
    else:
        records[1]["load_area"] = "RTO"

    with pytest.raises(ValueError, match=message):
        check_chunk(json.dumps(payload).encode(), CHUNK)


def test_client_retries_temporary_failures() -> None:
    waits: list[float] = []
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(429) if calls == 2 else _simulated_pjm(request)

    client = PJMSnapshotClient(
        KEY, httpx.Client(transport=httpx.MockTransport(flaky)), waits.append
    )

    assert len(check_chunk(client.fetch(CHUNK), CHUNK)) == 4
    assert waits == [22.0, 44.0]


@pytest.mark.parametrize(
    ("status", "message", "expected_calls"),
    [(401, "rejected the API key", 1), (400, "HTTP 400", 1), (503, "HTTP 503", 4)],
)
def test_client_reports_failures_without_key(
    status: int, message: str, expected_calls: int
) -> None:
    calls = 0

    def fail(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, text=KEY)

    with pytest.raises(RuntimeError, match=re.escape(message)) as caught:
        _client(httpx.MockTransport(fail)).fetch(CHUNK)

    assert calls == expected_calls
    assert KEY not in str(caught.value)


def test_api_key_must_be_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PJM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="PJM_API_KEY"):
        api_key_from_environment()
    monkeypatch.setenv("PJM_API_KEY", KEY)
    assert api_key_from_environment() == KEY
    with pytest.raises(ValueError, match="empty"):
        PJMSnapshotClient(" ")


@pytest.mark.parametrize("check_only", [True, False])
def test_cli_download(
    check_only: bool, protocol_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []
    monkeypatch.setenv("PJM_API_KEY", KEY)
    monkeypatch.setattr(
        cli, "check_snapshot_access", lambda *_: called.append("check") or 1
    )
    monkeypatch.setattr(
        cli, "download_snapshot", lambda *_: called.append("download") or 1
    )
    arguments = ["one-shot", "download", "--protocol", str(protocol_path)]
    monkeypatch.setattr(
        "sys.argv", ["gridcast", *arguments, *(["--check-access"] * check_only)]
    )

    cli.main()

    assert called == ["check" if check_only else "download"]
