"""Download the authorized PJM snapshot declared by a frozen protocol."""

import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import httpx
import pandas as pd

from gridcast.columns import Col
from gridcast.frozen_protocol import (
    FrozenEvaluationProtocol,
    _normalize_raw_records,
    _repo_root,
    _validate_dataset_frame,
    load_frozen_protocol,
    protocol_status,
    validate_raw_manifest,
)

LOGGER = logging.getLogger(__name__)
PJM_ENDPOINT = "https://api.pjm.com/api/v1/hrl_load_estimated"
PJM_KEY_VARIABLE = "PJM_API_KEY"
PJM_KEY_HEADER = "Ocp-Apim-Subscription-Key"
PJM_FIELDS = "datetime_beginning_utc;load_area;estimated_load_hourly"
MAX_ROWS_PER_REQUEST = 50_000
# Slow enough for PJM's published non-member limit of six requests per minute.
REQUEST_INTERVAL_SECONDS = 11.0
MAX_ATTEMPTS = 4
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_REPORTED_HOURS = 10


@dataclass(frozen=True)
class SnapshotChunk:
    """One half-open UTC request interval within a calendar year."""

    start: datetime
    end: datetime

    @property
    def rows(self) -> int:
        """Return the number of hours in the interval."""
        return int((self.end - self.start).total_seconds() / 3600)

    @property
    def url(self) -> str:
        """Return the credential-free request URL."""
        last_hour = self.end - timedelta(hours=1)
        query = urlencode(
            {
                "load_area": "PJME",
                "fields": PJM_FIELDS,
                "datetime_beginning_utc": (
                    f"{self.start:%m/%d/%Y %H:%M} to {last_hour:%m/%d/%Y %H:%M}"
                ),
                "sort": "datetime_beginning_utc",
                "order": "asc",
                "rowCount": MAX_ROWS_PER_REQUEST,
                "startRow": 1,
                "download": "true",
            }
        )
        return f"{PJM_ENDPOINT}?{query}"


def snapshot_chunks(start: datetime, end: datetime) -> list[SnapshotChunk]:
    """Split a UTC interval at calendar-year boundaries."""
    start, end = start.astimezone(UTC), end.astimezone(UTC)
    if end <= start:
        raise ValueError("snapshot interval must be positive")
    chunks = []
    while start < end:
        boundary = min(datetime(start.year + 1, 1, 1, tzinfo=UTC), end)
        chunks.append(SnapshotChunk(start, boundary))
        start = boundary
    return chunks


class PJMSnapshotClient:
    """Rate-limited client for the PJM estimated-load feed.

    Parameters
    ----------
    api_key : str
        PJM Data Miner subscription key, sent only as a request header.
    client : httpx.Client, optional
        Injected synchronous HTTP client, primarily for testing.
    sleep : callable, default=time.sleep
        Function used to wait between requests.
    """

    def __init__(
        self,
        api_key: str,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the client without contacting PJM."""
        if not api_key.strip():
            raise ValueError("PJM API key is empty")
        self._headers = {PJM_KEY_HEADER: api_key.strip()}
        self._client = client or httpx.Client(timeout=180.0)
        self._sleep = sleep
        self._started = False

    def fetch(self, chunk: SnapshotChunk) -> bytes:
        """Return the unmodified response bytes for one interval."""
        problem = "no response"
        for attempt in range(MAX_ATTEMPTS):
            if self._started:
                self._sleep(REQUEST_INTERVAL_SECONDS * 2**attempt)
            self._started = True
            try:
                response = self._client.get(chunk.url, headers=self._headers)
            except httpx.TransportError as error:
                problem = type(error).__name__
                continue
            if response.status_code == 200:
                return response.content
            problem = f"HTTP {response.status_code}"
            if response.status_code in {401, 403}:
                raise RuntimeError(f"PJM rejected the API key ({problem})")
            if response.status_code not in RETRY_STATUS_CODES:
                break
        raise RuntimeError(f"PJM request for {chunk.start:%Y} failed: {problem}")


def check_chunk(payload: bytes, chunk: SnapshotChunk) -> pd.DataFrame:
    """Require exactly one valid value per hour; never fill or drop rows."""
    records = json.loads(payload)
    if not isinstance(records, list):
        raise ValueError("raw PJM response must contain a JSON list")
    label = f"PJM data for {chunk.start:%Y}"
    if not records:
        raise ValueError(f"{label} has no PJME rows")
    data = _normalize_raw_records(records)
    timestamps = data[Col.TIMESTAMP]
    if timestamps.isna().any():
        raise ValueError(f"{label} has invalid timestamps")
    expected = pd.date_range(chunk.start, chunk.end, freq="h", inclusive="left")
    observed = pd.DatetimeIndex(timestamps)
    invalid = ~(data[Col.TARGET] > 0.0)
    problems = {
        "missing": expected.difference(observed),
        "duplicated": observed[observed.duplicated()],
        "unexpected": observed.difference(expected),
        "invalid": observed[invalid.to_numpy()],
    }
    found = [
        f"{len(hours)} {name} hours ("
        + ", ".join(f"{hour:%Y-%m-%dT%H:%MZ}" for hour in hours[:MAX_REPORTED_HOURS])
        + (", ..." if len(hours) > MAX_REPORTED_HOURS else "")
        + ")"
        for name, hours in problems.items()
        if len(hours)
    ]
    if found:
        raise ValueError(f"{label} is incomplete: " + "; ".join(found))
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f"{label} is not in chronological order")
    return data


def api_key_from_environment() -> str:
    """Read the PJM key from the environment."""
    api_key = os.environ.get(PJM_KEY_VARIABLE, "")
    if not api_key.strip():
        raise ValueError(f"set {PJM_KEY_VARIABLE} to a PJM Data Miner key")
    return api_key


def check_snapshot_access(protocol_path: Path, client: PJMSnapshotClient) -> int:
    """Check the key and first year only, which is training data; write nothing."""
    protocol = load_frozen_protocol(protocol_path)
    first = snapshot_chunks(
        protocol.dataset.start_inclusive, protocol.dataset.end_exclusive
    )[0]
    return len(check_chunk(client.fetch(first), first))


def _require_downloadable(
    protocol_path: Path, protocol: FrozenEvaluationProtocol
) -> None:
    status = protocol_status(protocol_path)
    if protocol.status != "draft":
        raise ValueError("only a draft protocol can download its snapshot")
    if not status["protocol_matches_head"]:
        raise ValueError("protocol must be committed before downloading data")
    if datetime.now(UTC) < protocol.dataset.end_exclusive:
        raise ValueError("snapshot period has not ended")


def download_snapshot(protocol_path: Path, client: PJMSnapshotClient) -> int:
    """Download, validate and store the declared snapshot.

    Files are published only after the full snapshot passes the same checks used
    when freezing. Existing files are never replaced.

    Parameters
    ----------
    protocol_path : Path
        Committed draft protocol.
    client : PJMSnapshotClient
        Authorized PJM client.

    Returns
    -------
    int
        Number of hourly rows stored.
    """
    protocol_path = protocol_path.resolve(strict=True)
    protocol = load_frozen_protocol(protocol_path)
    _require_downloadable(protocol_path, protocol)
    root = _repo_root(protocol_path)
    dataset = protocol.dataset
    chunks = snapshot_chunks(dataset.start_inclusive, dataset.end_exclusive)
    raw_paths = [f"data/frozen/pjme_raw_{chunk.start:%Y}.json" for chunk in chunks]
    # The manifest is published last, so its presence marks a complete snapshot.
    outputs = [*raw_paths, dataset.path, dataset.raw_manifest_path]
    if any((root / path).exists() or (root / path).is_symlink() for path in outputs):
        raise ValueError("snapshot files already exist and will not be replaced")

    destination = root / "data" / "frozen"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".download-", dir=destination) as name:
        staging = Path(name)
        (staging / "data" / "frozen").mkdir(parents=True)
        entries = []
        for chunk, path in zip(chunks, raw_paths, strict=True):
            payload = client.fetch(chunk)
            check_chunk(payload, chunk)
            (staging / path).write_bytes(payload)
            entries.append(
                {
                    "path": path,
                    "request_url": chunk.url,
                    "start_inclusive": chunk.start.isoformat(),
                    "end_exclusive": chunk.end.isoformat(),
                    "rows": chunk.rows,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
            LOGGER.info("Downloaded %s: %d hours", f"{chunk.start:%Y}", chunk.rows)
        manifest = {
            "schema_version": 1,
            "source_endpoint": PJM_ENDPOINT,
            "area": dataset.area,
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "license_scope": dataset.license_scope,
            "api_key_recorded": False,
            "total_rows": sum(chunk.rows for chunk in chunks),
            "chunks": entries,
        }
        manifest_path = staging / dataset.raw_manifest_path
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
        _, raw_data, _ = validate_raw_manifest(manifest_path, protocol, staging)
        data = _validate_dataset_frame(raw_data, protocol)
        data.to_parquet(staging / dataset.path, index=False)
        if not pd.read_parquet(staging / dataset.path).equals(data):
            raise ValueError("Parquet snapshot does not match the raw records")
        for path in outputs:
            os.replace(staging / path, root / path)
    return len(data)
