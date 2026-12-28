# Frozen one-shot evaluation

GridCast reserves a recent PJM East period for a future one-shot evaluation. The
protocol is committed before project-level access to the snapshot, model
execution, scoring, or result inspection. Because the period is already public,
this is a project-process preregistration, not proof that nobody has inspected
the data or that foundation-model pretraining excludes it.

## Current state

The tracked protocol is `protocols/pjme-2025-06-v1.json`. Its state is `draft`.
Dataset hashes are intentionally `null`, and no GridCast command can train or
score models from this protocol. This phase adds only schema validation, status
reporting, and local snapshot freezing.

```bash
uv run gridcast one-shot status \
  --protocol protocols/pjme-2025-06-v1.json
```

## Frozen period

All timestamps are UTC interval-beginning timestamps.

| Partition | Start inclusive | End exclusive | Hours |
|---|---|---|---:|
| Snapshot | 2011-01-01 05:00 | 2026-06-29 04:00 | 135,791 |
| Validation | 2025-02-10 04:00 | 2025-06-02 04:00 | 2,688 |
| Evaluation | 2025-06-02 04:00 | 2026-06-29 04:00 | 9,408 |

The first 336 snapshot hours cover feature warm-up. Training uses the whole history
before each origin: in the [origin study](ORIGIN_FEATURES.md), limiting it to five
years raised the error. Validation consists of 14 folds and evaluation of 49 folds.

Each fold forecasts 168 hours. Fold origins are 192 hours apart, so every fold starts
one UTC weekday later than the previous one: evaluation has seven folds for each start
day and validation has two. Horizons never overlap, and the 24 hours between them are
not scored (8,232 scored evaluation hours). With a fixed start day, first-day errors
would describe a single weekday; the historical holdout always starts on a Friday.

## Target source

The target is the official PJM Data Miner feed:

```text
GET https://api.pjm.com/api/v1/hrl_load_estimated
load_area=PJME
```

The unique key is `datetime_beginning_utc`; `estimated_load_hourly` maps to
`load_mw`. The subscription key must be sent only through the
`Ocp-Apim-Subscription-Key` header and must never appear in URLs, manifests,
logs, or repository files.

PJM API access requires an individually provisioned key. Data Miner information
is for internal use unless an effective PJM-issued Redistribution License applies.
Therefore:

- raw responses and normalized data remain under ignored `data/` paths;
- the draft declares `internal-use-only` until redistribution permission exists;
- public artifacts must not include actual load values or recoverable raw data
  without explicit permission;
- estimated load is an unversioned snapshot and may be revised later, so frozen
  bytes and hashes are authoritative for this experiment.

## Raw snapshot manifest

Before freezing, an authorized custodian creates
`data/frozen/pjme_20110101_20260629_raw_manifest.json` according to
`schemas/pjm-snapshot-manifest-v1.schema.json`. It records retrieval time,
redacted request URLs, contiguous UTC chunk boundaries, row counts, and SHA-256
for every raw response. `api_key_recorded` must be `false`.

The normalized Parquet contains exactly `dte_reference_date` and `load_mw`.
Timestamps must be timezone-aware UTC, hourly, unique, and gap-free; targets must
be finite and strictly positive. No interpolation, duplicate averaging, or
missing-target repair is permitted.

## Download command

Set `PJM_API_KEY` in the environment. First check the key and data coverage:

```bash
uv run gridcast one-shot download \
  --protocol protocols/pjme-2025-06-v1.json --check-access
```

This requests only the first year, which is training data, and writes nothing.
Remove `--check-access` to download the whole snapshot. The command requires a
committed draft, makes one request per UTC calendar year, waits between requests
and never replaces existing files. Missing, duplicated or invalid hours stop the
download; they are reported, not filled. Files are stored only when the complete
snapshot passes the checks used by `freeze`.

The command does not download the official PJM forecasts. So far it has been
tested only with simulated responses.

## Freeze command

Once authorized data and the raw manifest exist:

```bash
uv run gridcast one-shot freeze \
  --protocol protocols/pjme-2025-06-v1.json \
  --dataset data/frozen/pjme_utc_20110101_20260629.parquet \
  --raw-manifest data/frozen/pjme_20110101_20260629_raw_manifest.json
```

The command accepts only a committed draft in a clean worktree. It validates all
135,791 raw PJM records, reconstructs the canonical two-column dataset from the
same bytes that are hashed, requires an exact match with the Parquet snapshot,
and records file/dataframe/manifest hashes and retrieval time. Paths must be
regular non-symlink files under `data/frozen`. An exclusive lock and atomic
replacement make the transition single-use; there is no overwrite option.
The frozen document records the draft protocol SHA-256, its Git commit, and the
freeze timestamp in `freeze_receipt`.

After a successful freeze, commit only the updated protocol in a second commit
and create the declared signed/protected tag there. The receipt continues to
identify the prior clean draft commit, preserving the preregistration chain.

## Fixed model family

The protocol specifies, but does not execute:

- daily seasonal naive;
- LightGBM and CatBoost validation candidates;
- `tabular_validation_selected_v1`, selected only from validation MAE;
- TimesFM 2.5 zero-shot;
- TimesFM 3 zero-shot, restricted to non-commercial research.

The pre-specified family contains six pairwise comparisons among daily naive, the
validation-selected policy, TimesFM 2.5, and TimesFM 3. Direct LightGBM and
CatBoost evaluation metrics are descriptive and do not add post-selection
hypotheses.

## Tabular features

Tabular models use the delayed load and calendar features, federal holidays with the
days around them, and the load known at the origin. Training origins are 47 hours
apart, so they rotate through every hour of the week.

Holidays were checked on August 2014 to August 2017: they did not change the overall
error (2 MW, 95% interval [-15, 21]) but lowered it from 3,045 to 2,849 MW on holidays
and adjacent days.

## Prediction intervals

The 80% interval is evaluated for LightGBM, TimesFM 2.5, and TimesFM 3. Each is reported
raw and with a conformal correction learned from all folds completed before the origin.
The report includes coverage, mean width, interval score, and coverage per fold, by
horizon day and by season. The first evaluation folds are calibrated only on February to
May, so summer coverage may start off target. These results are descriptive.

## Official PJM forecast

PJM's `load_frcstd_hist` feed records when each forecast was issued. For the first 24
hours of each fold, the protocol compares the models with the latest PJM forecast issued
at or before the origin.

PJM publishes this forecast for `MIDATL`, not `PJME`, and no official source confirms that
the two areas match. The comparison is therefore descriptive, and it is omitted if the
mean difference between `MIDATL` forecasts and `PJME` load exceeds 2% in validation. PJM
also uses weather forecasts that the other models do not have. On the other hand, the models
read load up to the hour before the origin, while the estimated feed is published only
twice a week. The setup assumes immediate access to load and is not a live simulation.

## Future gated phases

Protocol-controlled one-shot model execution remains intentionally unavailable.
Existing exploratory benchmark commands still accept arbitrary input paths and
must not be pointed at the frozen snapshot. A later PR must add:

```text
draft -> frozen -> armed -> selected -> forecasting -> ready_to_score -> sealed
```

Before `armed`, it must require the frozen protocol committed unchanged at a
clean `HEAD`, the declared frozen tag, manual confirmation of protocol SHA-256,
matching local data hashes, and no prior sealed/aborted run. Prediction artifacts
must not contain targets or metrics. Scoring must be single-use, lock-protected,
and terminal on failure. No `one-shot all` command should be introduced.

The evaluation is weekly prequential: all target observations before a fold origin,
including the unscored day, are available to that fold. Tabular models are refit each fold,
and foundation contexts update each fold.

The weekly mode is prequential: after each completed fold, observed targets may
enter the next fold’s training history and foundation-model context. Tabular
models are refit for every fold. Timestamps and fold boundaries use UTC; calendar and
holiday features use the America/New_York clock, like the serving model.
