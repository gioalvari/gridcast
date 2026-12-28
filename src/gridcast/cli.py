import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from gridcast.backtesting import BacktestConfig, rolling_backtest
from gridcast.benchmark import (
    BenchmarkConfig,
    run_pjme_benchmark,
    write_benchmark_artifacts,
)
from gridcast.columns import HISTORICAL_HOLDOUT_SPLIT
from gridcast.contracts import ForecastContract
from gridcast.data import generate_synthetic_load
from gridcast.eda import create_eda_report
from gridcast.entsoe import ITALY_BIDDING_ZONE, ingest_entsoe_actual_load
from gridcast.frozen_protocol import freeze_protocol, protocol_status
from gridcast.model_comparison import (
    ComparisonConfig,
    load_comparison_inputs,
    run_model_comparison,
    write_comparison_artifacts,
)
from gridcast.one_shot import (
    SPLITS,
    arm_protocol,
    forecast_tabular,
    run_state,
    select_tabular,
)
from gridcast.origin_study import (
    CONFIRMATION_CONFIG,
    OriginStudyConfig,
    run_origin_study,
    write_origin_study,
)
from gridcast.performance import (
    PerformanceConfig,
    run_performance_benchmark,
    write_performance_artifacts,
)
from gridcast.pjm import ingest_pjme
from gridcast.pjm_snapshot import (
    PJMSnapshotClient,
    api_key_from_environment,
    check_snapshot_access,
    download_snapshot,
)
from gridcast.probabilistic import (
    ProbabilisticConfig,
    run_probabilistic_benchmark,
    write_probabilistic_artifacts,
)
from gridcast.provenance import git_commit
from gridcast.serving.bundle import (
    DEFAULT_CALIBRATION_HOURS,
    load_bundle,
    train_bundle,
    write_bundle,
)
from gridcast.serving.registry import publish_bundle
from gridcast.serving.rollout import (
    EnvoyTrafficController,
    PrometheusMetricsSource,
    policy_from_dict,
    run_rollout,
)
from gridcast.weather import ingest_temperature
from gridcast.weather_runs import ArchivedWeatherClient, validate_weather_run_coverage

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the GridCast command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured top-level parser.
    """
    parser = argparse.ArgumentParser(
        prog="gridcast",
        description="Reproducible energy forecasting experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run the synthetic baseline demo")
    demo.add_argument("--periods", type=int, default=24 * 140)
    demo.add_argument("--initial-window", type=int, default=24 * 84)
    demo.add_argument("--horizon", type=int, default=24 * 7)
    demo.add_argument("--step", type=int, default=24 * 7)
    demo.add_argument("--seasonal-period", type=int, default=24 * 7)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--output-dir", type=Path, default=Path("artifacts/demo"))
    data = subparsers.add_parser("data", help="manage public energy datasets")
    data_subparsers = data.add_subparsers(dest="data_command", required=True)
    download = data_subparsers.add_parser(
        "download", help="download and prepare PJME hourly load"
    )
    download.add_argument(
        "--raw-path", type=Path, default=Path("data/raw/PJME_hourly.csv")
    )
    download.add_argument(
        "--output", type=Path, default=Path("data/processed/pjme_hourly.parquet")
    )
    download.add_argument(
        "--report", type=Path, default=Path("artifacts/data/pjme_quality.json")
    )
    download.add_argument("--force", action="store_true")
    weather = data_subparsers.add_parser(
        "weather", help="download and prepare Philadelphia ERA5 temperature"
    )
    weather.add_argument(
        "--raw-path", type=Path, default=Path("data/raw/philadelphia_era5.json")
    )
    weather.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/philadelphia_temperature.parquet"),
    )
    weather.add_argument(
        "--report", type=Path, default=Path("artifacts/data/weather_quality.json")
    )
    weather.add_argument("--force", action="store_true")
    entsoe = data_subparsers.add_parser(
        "entsoe", help="download ENTSO-E actual total load"
    )
    entsoe.add_argument("--start", required=True, help="inclusive date, YYYY-MM-DD")
    entsoe.add_argument("--end", required=True, help="exclusive date, YYYY-MM-DD")
    entsoe.add_argument("--area", default=ITALY_BIDDING_ZONE)
    entsoe.add_argument("--raw-dir", type=Path, default=Path("data/raw/entsoe"))
    entsoe.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/entsoe_italy_actual_load.parquet"),
    )
    entsoe.add_argument(
        "--report", type=Path, default=Path("artifacts/data/entsoe_quality.json")
    )
    entsoe.add_argument("--force", action="store_true")
    eda = subparsers.add_parser("eda", help="create PJME exploratory analysis")
    eda.add_argument(
        "--input", type=Path, default=Path("data/processed/pjme_hourly.parquet")
    )
    eda.add_argument("--output-dir", type=Path, default=Path("artifacts/eda"))
    benchmark = subparsers.add_parser(
        "benchmark", help="benchmark baselines and LightGBM on PJME"
    )
    benchmark.add_argument(
        "--input", type=Path, default=Path("data/processed/pjme_hourly.parquet")
    )
    benchmark.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/benchmark")
    )
    benchmark.add_argument(
        "--weather",
        type=Path,
        default=Path("data/processed/philadelphia_temperature.parquet"),
    )
    benchmark.add_argument("--without-exogenous", action="store_true")
    benchmark.add_argument("--horizon", type=int, default=24 * 7)
    benchmark.add_argument("--validation-folds", type=int, default=12)
    benchmark.add_argument("--holdout-folds", type=int, default=52)
    benchmark.add_argument("--max-train-hours", type=int, default=24 * 365 * 5)
    benchmark.add_argument("--n-estimators", type=int, default=300)
    benchmark.add_argument(
        "--extended-models",
        action="store_true",
        help=(
            "add CatBoost, XGBoost, histogram boosting, and validation-selected AutoML"
        ),
    )
    probabilistic = subparsers.add_parser(
        "probabilistic", help="run quantile and conformal PJME benchmark"
    )
    probabilistic.add_argument(
        "--input", type=Path, default=Path("data/processed/pjme_hourly.parquet")
    )
    probabilistic.add_argument(
        "--weather",
        type=Path,
        default=Path("data/processed/philadelphia_temperature.parquet"),
    )
    probabilistic.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/probabilistic")
    )
    probabilistic.add_argument("--horizon", type=int, default=24 * 7)
    probabilistic.add_argument("--validation-folds", type=int, default=12)
    probabilistic.add_argument("--holdout-folds", type=int, default=52)
    probabilistic.add_argument("--max-train-hours", type=int, default=24 * 365 * 5)
    probabilistic.add_argument("--n-estimators", type=int, default=300)
    probabilistic.add_argument("--rolling-window-folds", type=int, default=12)
    origin_study = subparsers.add_parser(
        "origin-study",
        help="compare forecast-origin features on a validation year, without holdout",
    )
    origin_study.add_argument(
        "--input", type=Path, default=Path("data/processed/pjme_hourly.parquet")
    )
    origin_study.add_argument(
        "--weather",
        type=Path,
        default=Path("data/processed/philadelphia_temperature.parquet"),
    )
    origin_study.add_argument(
        "--confirmation",
        action="store_true",
        help="use the two earlier years with rotating start weekdays",
    )
    origin_study.add_argument("--output-dir", type=Path)
    comparison = subparsers.add_parser(
        "comparison", help="compare paired weekly MAE with block bootstrap"
    )
    comparison.add_argument(
        "--benchmark",
        type=Path,
        default=Path("artifacts/benchmark/forecasts.parquet"),
    )
    comparison.add_argument(
        "--timesfm25",
        type=Path,
        default=Path("artifacts/foundation/timesfm-2.5-200m/forecasts.parquet"),
    )
    comparison.add_argument(
        "--timesfm3",
        type=Path,
        default=Path("artifacts/foundation/timesfm-3.0/forecasts.parquet"),
    )
    comparison.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/model-comparison")
    )
    comparison.add_argument("--bootstrap-replicates", type=int, default=100_000)
    comparison.add_argument("--block-length-folds", type=int, default=4)
    comparison.add_argument("--seed", type=int, default=20_260_903)
    comparison.add_argument("--expected-folds", type=int, default=52)
    comparison.add_argument("--observations-per-fold", type=int, default=168)
    one_shot = subparsers.add_parser(
        "one-shot", help="manage a frozen one-shot evaluation protocol"
    )
    one_shot_subparsers = one_shot.add_subparsers(
        dest="one_shot_command", required=True
    )
    one_shot_status = one_shot_subparsers.add_parser(
        "status", help="validate and display protocol status without model execution"
    )
    one_shot_status.add_argument("--protocol", type=Path, required=True)
    one_shot_freeze = one_shot_subparsers.add_parser(
        "freeze", help="freeze hashes for an authorized local dataset snapshot"
    )
    one_shot_freeze.add_argument("--protocol", type=Path, required=True)
    one_shot_freeze.add_argument("--dataset", type=Path, required=True)
    one_shot_freeze.add_argument("--raw-manifest", type=Path, required=True)
    one_shot_download = one_shot_subparsers.add_parser(
        "download", help="download the declared PJM snapshot with your own key"
    )
    one_shot_download.add_argument("--protocol", type=Path, required=True)
    one_shot_download.add_argument(
        "--check-access",
        action="store_true",
        help="check the key and first training year without writing files",
    )
    one_shot_arm = one_shot_subparsers.add_parser(
        "arm", help="open the single run of a frozen protocol"
    )
    one_shot_arm.add_argument("--protocol", type=Path, required=True)
    one_shot_arm.add_argument(
        "--confirm-sha256", required=True, help="protocol SHA-256 shown by status"
    )
    one_shot_forecast = one_shot_subparsers.add_parser(
        "forecast", help="store baseline and tabular forecasts without scoring"
    )
    one_shot_forecast.add_argument("--protocol", type=Path, required=True)
    one_shot_forecast.add_argument("--split", choices=SPLITS, required=True)
    one_shot_select = one_shot_subparsers.add_parser(
        "select", help="choose the tabular model from validation errors"
    )
    one_shot_select.add_argument("--protocol", type=Path, required=True)
    performance = subparsers.add_parser(
        "performance", help="benchmark local fit and inference performance"
    )
    performance.add_argument(
        "--input", type=Path, default=Path("data/processed/pjme_hourly.parquet")
    )
    performance.add_argument(
        "--weather",
        type=Path,
        default=Path("data/processed/philadelphia_temperature.parquet"),
    )
    performance.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/performance")
    )
    performance.add_argument("--horizon", type=int, default=24 * 7)
    performance.add_argument("--max-train-hours", type=int, default=24 * 365 * 5)
    performance.add_argument("--n-estimators", type=int, default=300)
    performance.add_argument("--warmup-runs", type=int, default=5)
    performance.add_argument("--repetitions", type=int, default=100)
    day_ahead = subparsers.add_parser(
        "day-ahead", help="inspect operational Italian forecast contracts"
    )
    day_ahead_subparsers = day_ahead.add_subparsers(
        dest="day_ahead_command", required=True
    )
    contract = day_ahead_subparsers.add_parser(
        "contract", help="print the day-ahead timing contract"
    )
    contract.add_argument("--delivery-date", required=True)
    check_weather = day_ahead_subparsers.add_parser(
        "check-weather", help="validate one archived ECMWF run"
    )
    check_weather.add_argument("--delivery-date", required=True)
    model = subparsers.add_parser("model", help="package and publish serving models")
    model_subparsers = model.add_subparsers(dest="model_command", required=True)
    package = model_subparsers.add_parser(
        "package", help="train and write a model bundle"
    )
    package.add_argument("--version", required=True)
    package.add_argument("--output-dir", type=Path, required=True)
    source = package.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--synthetic", action="store_true")
    package.add_argument("--n-estimators", type=int, default=300)
    package.add_argument(
        "--calibration-hours",
        type=int,
        help="trailing calibration hours (default: 52 weeks, or 4 with --synthetic)",
    )
    package.add_argument(
        "--timezone",
        help="IANA timezone of the load calendar; required for data without one",
    )
    verify = model_subparsers.add_parser("verify", help="verify a model bundle")
    verify.add_argument("directory", type=Path)
    publish = model_subparsers.add_parser("publish", help="publish an immutable bundle")
    publish.add_argument("directory", type=Path)
    publish.add_argument("--uri", required=True)
    rollout = subparsers.add_parser(
        "rollout", help="progressively route traffic to a canary"
    )
    rollout.add_argument("--prometheus-url", required=True)
    rollout.add_argument("--envoy-admin-url", required=True)
    rollout.add_argument("--policy", type=Path, required=True)
    rollout.add_argument("--report", type=Path, required=True)
    rollout.add_argument("--dry-run", action="store_true")
    return parser


def run_demo(args: argparse.Namespace) -> dict[str, float | int]:
    """Run the synthetic baseline experiment and persist its artifacts.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed demo command arguments.

    Returns
    -------
    dict
        Aggregate backtest metrics.
    """
    config = BacktestConfig(
        initial_window=args.initial_window,
        horizon=args.horizon,
        step=args.step,
        seasonal_period=args.seasonal_period,
    )
    data = generate_synthetic_load(periods=args.periods, seed=args.seed)
    result = rolling_backtest(data, config)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data.to_csv(output_dir / "load.csv", index=False)
    result.forecasts.to_csv(output_dir / "forecasts.csv", index=False)
    result.metrics.to_csv(output_dir / "metrics.csv", index=False)
    report: dict[str, object] = {
        "model": "seasonal_naive",
        "data": {"periods": args.periods, "seed": args.seed},
        "backtest": {
            "initial_window": config.initial_window,
            "horizon": config.horizon,
            "step": config.step,
            "seasonal_period": config.seasonal_period,
        },
        "metrics": result.summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Wrote demo artifacts to %s", output_dir.resolve())
    return result.summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the GridCast command-line interface.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments to parse. Defaults to process arguments.

    Returns
    -------
    int
        Process exit status.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        summary = run_demo(args)
        LOGGER.info(
            "Backtest complete: %d folds, MAE %.2f MW, MASE %.3f",
            summary["folds"],
            summary["mae"],
            summary["mase"],
        )
    elif args.command == "data" and args.data_command == "download":
        report = ingest_pjme(
            args.raw_path,
            args.output,
            args.report,
            force=args.force,
        )
        LOGGER.info(
            "Prepared %d hourly observations (%d duplicates, %d imputed hours)",
            report.output_rows,
            report.duplicate_timestamps,
            report.imputed_observations,
        )
    elif args.command == "data" and args.data_command == "weather":
        weather_report = ingest_temperature(
            args.raw_path,
            args.output,
            args.report,
            force=args.force,
        )
        LOGGER.info(
            "Prepared %d hourly temperature observations from %s to %s",
            weather_report.observations,
            weather_report.start,
            weather_report.end,
        )
    elif args.command == "data" and args.data_command == "entsoe":
        start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=UTC)
        end = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=UTC)
        entsoe_report = ingest_entsoe_actual_load(
            args.raw_dir,
            args.output,
            args.report,
            start,
            end,
            area=args.area,
            force=args.force,
        )
        LOGGER.info(
            "Prepared %d ENTSO-E load observations at %d-minute resolution",
            entsoe_report.observations,
            entsoe_report.resolution_minutes,
        )
    elif args.command == "eda":
        eda_summary = create_eda_report(pd.read_parquet(args.input), args.output_dir)
        LOGGER.info(
            "EDA complete: %d observations from %s to %s",
            eda_summary["observations"],
            eda_summary["start"],
            eda_summary["end"],
        )
    elif args.command == "benchmark":
        benchmark_config = BenchmarkConfig(
            horizon=args.horizon,
            validation_folds=args.validation_folds,
            holdout_folds=args.holdout_folds,
            max_train_hours=args.max_train_hours,
            n_estimators=args.n_estimators,
            extended_models=args.extended_models,
        )
        weather_data = None
        if not args.without_exogenous:
            if not args.weather.exists():
                msg = f"weather data not found at {args.weather}; run `make weather`"
                raise FileNotFoundError(msg)
            weather_data = pd.read_parquet(args.weather)
        load_data = pd.read_parquet(args.input)
        benchmark_result = run_pjme_benchmark(load_data, benchmark_config, weather_data)
        write_benchmark_artifacts(
            benchmark_result,
            benchmark_config,
            args.output_dir,
            load_data,
            weather_data,
        )
        holdout_leaderboard = benchmark_result.leaderboard.loc[
            benchmark_result.leaderboard["split"].eq(HISTORICAL_HOLDOUT_SPLIT)
        ]
        winner = holdout_leaderboard.iloc[0]
        LOGGER.info(
            "Lowest observed historical-holdout MAE: %s, %.2f MW, MASE %.3f",
            winner["model"],
            winner["mae"],
            winner["mase"],
        )
    elif args.command == "probabilistic":
        probabilistic_config = ProbabilisticConfig(
            horizon=args.horizon,
            validation_folds=args.validation_folds,
            holdout_folds=args.holdout_folds,
            max_train_hours=args.max_train_hours,
            n_estimators=args.n_estimators,
            rolling_window_folds=args.rolling_window_folds,
        )
        load_data = pd.read_parquet(args.input)
        weather_data = pd.read_parquet(args.weather)
        probabilistic_result = run_probabilistic_benchmark(
            load_data, weather_data, probabilistic_config
        )
        write_probabilistic_artifacts(
            probabilistic_result,
            probabilistic_config,
            args.output_dir,
            load_data,
            weather_data,
        )
        holdout_metrics = probabilistic_result.metrics.loc[
            probabilistic_result.metrics["split"].eq(HISTORICAL_HOLDOUT_SPLIT)
        ].iloc[0]
        LOGGER.info(
            "Historical holdout: raw %.3f, global %.3f, hourly %.3f, rolling %.3f",
            holdout_metrics["raw_coverage"],
            holdout_metrics["calibrated_coverage"],
            holdout_metrics["hourly_calibrated_coverage"],
            holdout_metrics["rolling_calibrated_coverage"],
        )
    elif args.command == "origin-study":
        study_config = CONFIRMATION_CONFIG if args.confirmation else OriginStudyConfig()
        study_name = "origin-confirmation" if args.confirmation else "origin-study"
        study_summary = write_origin_study(
            run_origin_study(
                pd.read_parquet(args.input),
                pd.read_parquet(args.weather),
                study_config,
            ),
            study_config,
            args.output_dir or Path("artifacts") / study_name,
        )
        LOGGER.info(
            "Origin study comparisons:\n%s",
            json.dumps(
                {
                    name: study_summary[name]
                    for name in study_summary
                    if name.endswith("comparisons")
                },
                indent=2,
            ),
        )
    elif args.command == "comparison":
        comparison_config = ComparisonConfig(
            bootstrap_replicates=args.bootstrap_replicates,
            block_length_folds=args.block_length_folds,
            seed=args.seed,
            sensitivity_block_lengths=tuple(
                sorted(
                    {
                        min(2, args.expected_folds),
                        args.block_length_folds,
                        min(6, args.expected_folds),
                        min(8, args.expected_folds),
                        min(13, args.expected_folds),
                        min(26, args.expected_folds),
                    }
                )
            ),
            expected_folds=args.expected_folds,
            observations_per_fold=args.observations_per_fold,
        )
        forecasts = load_comparison_inputs(
            args.benchmark,
            args.timesfm25,
            args.timesfm3,
        )
        comparison_result = run_model_comparison(forecasts, comparison_config)
        write_comparison_artifacts(
            comparison_result,
            comparison_config,
            args.output_dir,
            {
                "benchmark": args.benchmark,
                "timesfm_2_5": args.timesfm25,
                "timesfm_3": args.timesfm3,
            },
        )
        LOGGER.info(
            "Wrote %d paired model comparisons to %s",
            len(comparison_result.comparisons),
            args.output_dir.resolve(),
        )
    elif args.command == "one-shot":
        if args.one_shot_command == "status":
            LOGGER.info(
                "Frozen protocol status:\n%s",
                json.dumps(
                    protocol_status(args.protocol)
                    | {"run_state": run_state(args.protocol)},
                    indent=2,
                ),
            )
        elif args.one_shot_command == "freeze":
            frozen = freeze_protocol(args.protocol, args.dataset, args.raw_manifest)
            LOGGER.info(
                "Frozen protocol %s with %d rows",
                frozen.protocol_id,
                frozen.dataset.rows,
            )
        elif args.one_shot_command == "arm":
            arm_protocol(args.protocol, args.confirm_sha256)
            LOGGER.info("Protocol armed")
        elif args.one_shot_command == "forecast":
            forecast_tabular(args.protocol, args.split)
            LOGGER.info("Stored %s tabular forecasts", args.split)
        elif args.one_shot_command == "select":
            LOGGER.info("Selected tabular model: %s", select_tabular(args.protocol))
        elif args.one_shot_command == "download":
            client = PJMSnapshotClient(api_key_from_environment())
            if args.check_access:
                rows = check_snapshot_access(args.protocol, client)
                LOGGER.info("PJM access works: first year has %d hours", rows)
            else:
                rows = download_snapshot(args.protocol, client)
                LOGGER.info("Stored PJM snapshot with %d hours", rows)
    elif args.command == "performance":
        performance_config = PerformanceConfig(
            horizon=args.horizon,
            max_train_hours=args.max_train_hours,
            n_estimators=args.n_estimators,
            warmup_runs=args.warmup_runs,
            repetitions=args.repetitions,
        )
        performance_result = run_performance_benchmark(
            pd.read_parquet(args.input),
            pd.read_parquet(args.weather),
            performance_config,
        )
        write_performance_artifacts(
            performance_result, performance_config, args.output_dir
        )
        fastest = performance_result.measurements.sort_values(
            "prediction_median_ms"
        ).iloc[0]
        LOGGER.info(
            "Fastest weekly inference: %s at %.3f ms median",
            fastest["model"],
            fastest["prediction_median_ms"],
        )
    elif args.command == "day-ahead":
        delivery_date = date.fromisoformat(args.delivery_date)
        contract = ForecastContract()
        if args.day_ahead_command == "contract":
            LOGGER.info(
                "Day-ahead contract:\n%s",
                json.dumps(contract.summary(delivery_date), indent=2),
            )
        elif args.day_ahead_command == "check-weather":
            run = contract.weather_run(delivery_date)
            contract.assert_run_available(run, delivery_date)
            weather = ArchivedWeatherClient().fetch_run(run, delivery_date)
            counts = validate_weather_run_coverage(weather, contract, delivery_date)
            LOGGER.info(
                "Archived weather run valid for %d nodes and %d delivery hours",
                len(counts),
                len(contract.delivery_intervals(delivery_date)),
            )
    elif args.command == "model" and args.model_command == "package":
        data = (
            generate_synthetic_load(periods=24 * 7 * 10)
            if args.synthetic
            else _load_canonical_data(args.data)
        )
        trained = train_bundle(
            data,
            args.version,
            n_estimators=args.n_estimators,
            timezone=args.timezone,
            calibration_hours=args.calibration_hours
            or (24 * 7 * 4 if args.synthetic else DEFAULT_CALIBRATION_HOURS),
            git_commit=git_commit(),
        )
        output = write_bundle(trained, args.output_dir)
        LOGGER.info("Wrote model bundle %s to %s", args.version, output.resolve())
    elif args.command == "model" and args.model_command == "verify":
        bundle = load_bundle(args.directory)
        LOGGER.info(
            "Verified model bundle %s (%d training rows)",
            bundle.manifest.model_version,
            bundle.manifest.training.rows,
        )
    elif args.command == "model" and args.model_command == "publish":
        publish_bundle(args.directory, args.uri)
        LOGGER.info("Published model bundle to %s", args.uri)
    elif args.command == "rollout":
        policy = policy_from_dict(json.loads(args.policy.read_text(encoding="utf-8")))
        rollout_report = run_rollout(
            policy,
            PrometheusMetricsSource(args.prometheus_url),
            EnvoyTrafficController(args.envoy_admin_url),
            dry_run=args.dry_run,
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(rollout_report.as_dict(), indent=2) + "\n", encoding="utf-8"
        )
        LOGGER.info(
            "Rollout %s; report written to %s", rollout_report.outcome, args.report
        )
        if rollout_report.outcome == "rolled_back":
            return 2
    return 0


def _load_canonical_data(path: Path) -> pd.DataFrame:
    """Load a canonical PJME serving frame from parquet or CSV."""
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, parse_dates=["dte_reference_date"])
    raise ValueError("--data must reference a canonical parquet or CSV file")
