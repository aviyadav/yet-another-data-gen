"""Benchmark the in-memory event generation paths without Parquet I/O."""

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from event_generator._utils import nonnegative_int, positive_int
from event_generator.data import EventArrays, generate_event_arrays
from event_generator.pandas_writer import generate_events_chunk
from event_generator.parallel_writer import generate_events_frame

Runner = Callable[[int, int], object]
SizeCalculator = Callable[[object], int]


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """One generation path to measure."""

    key: str
    label: str
    runner: Runner
    size_bytes: SizeCalculator


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Timing samples and derived metrics for one benchmark case."""

    key: str
    label: str
    rows: int
    samples_seconds: tuple[float, ...]
    output_size_bytes: int

    @property
    def median_seconds(self) -> float:
        return statistics.median(self.samples_seconds)

    @property
    def mean_seconds(self) -> float:
        return statistics.mean(self.samples_seconds)

    @property
    def minimum_seconds(self) -> float:
        return min(self.samples_seconds)

    @property
    def standard_deviation_seconds(self) -> float:
        if len(self.samples_seconds) == 1:
            return 0.0
        return statistics.pstdev(self.samples_seconds)

    @property
    def rows_per_second(self) -> float:
        return self.rows / self.median_seconds

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "rows": self.rows,
            "samples_seconds": list(self.samples_seconds),
            "median_seconds": self.median_seconds,
            "mean_seconds": self.mean_seconds,
            "minimum_seconds": self.minimum_seconds,
            "standard_deviation_seconds": self.standard_deviation_seconds,
            "rows_per_second": self.rows_per_second,
            "output_size_bytes": self.output_size_bytes,
        }


def _run_numpy(rows: int, seed: int) -> EventArrays:
    return generate_event_arrays(
        0,
        rows,
        id_dtype=np.int64,
        jitter_range=10,
        rng=np.random.default_rng(seed),
    )


def _run_pandas(rows: int, seed: int) -> pd.DataFrame:
    return generate_events_chunk(0, rows, rng=np.random.default_rng(seed))


def _run_polars(rows: int, seed: int) -> pl.DataFrame:
    return generate_events_frame(
        0,
        rows,
        id_dtype=np.uint64,
        rng=np.random.default_rng(seed),
    )


def _event_arrays_size(value: object) -> int:
    if not isinstance(value, EventArrays):
        raise TypeError("expected EventArrays benchmark output")
    return sum(
        array.nbytes
        for array in (
            value.event_ids,
            value.timestamps,
            value.user_ids,
            value.event_types,
            value.values,
        )
    )


def _pandas_size(value: object) -> int:
    if not isinstance(value, pd.DataFrame):
        raise TypeError("expected Pandas DataFrame benchmark output")
    return int(value.memory_usage(index=True, deep=True).sum())


def _polars_size(value: object) -> int:
    if not isinstance(value, pl.DataFrame):
        raise TypeError("expected Polars DataFrame benchmark output")
    return value.estimated_size()


BENCHMARK_CASES = {
    case.key: case
    for case in (
        BenchmarkCase("numpy", "NumPy EventArrays", _run_numpy, _event_arrays_size),
        BenchmarkCase("pandas", "Pandas DataFrame", _run_pandas, _pandas_size),
        BenchmarkCase("polars", "Polars DataFrame", _run_polars, _polars_size),
    )
}


def _run_once(case: BenchmarkCase, rows: int, seed: int) -> tuple[float, int]:
    gc.collect()
    garbage_collection_enabled = gc.isenabled()
    if garbage_collection_enabled:
        gc.disable()

    try:
        started_at = time.perf_counter_ns()
        output = case.runner(rows, seed)
        elapsed_seconds = (time.perf_counter_ns() - started_at) / 1_000_000_000
    finally:
        if garbage_collection_enabled:
            gc.enable()

    output_size_bytes = case.size_bytes(output)
    del output
    return elapsed_seconds, output_size_bytes


def run_benchmark(
    case: BenchmarkCase,
    *,
    rows: int,
    repeats: int,
    warmups: int,
    seed: int,
) -> BenchmarkResult:
    """Warm up and measure one benchmark case."""
    if rows <= 0:
        raise ValueError("rows must be greater than zero")
    if repeats <= 0:
        raise ValueError("repeats must be greater than zero")
    if warmups < 0:
        raise ValueError("warmups must be non-negative")

    for _ in range(warmups):
        _run_once(case, rows, seed)

    samples: list[float] = []
    output_size_bytes = 0
    for _ in range(repeats):
        elapsed_seconds, output_size_bytes = _run_once(case, rows, seed)
        samples.append(elapsed_seconds)

    return BenchmarkResult(
        key=case.key,
        label=case.label,
        rows=rows,
        samples_seconds=tuple(samples),
        output_size_bytes=output_size_bytes,
    )


def _format_bytes(byte_count: int) -> str:
    size = float(byte_count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:,.2f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def print_results(results: list[BenchmarkResult]) -> None:
    """Print a compact comparison table sorted in execution order."""
    print()
    print(
        f"{'Generator':<22} {'Median':>10} {'Minimum':>10} "
        f"{'Rows/sec':>15} {'Output size':>14}"
    )
    print("-" * 75)
    for result in results:
        print(
            f"{result.label:<22} "
            f"{result.median_seconds:>9.4f}s "
            f"{result.minimum_seconds:>9.4f}s "
            f"{result.rows_per_second:>15,.0f} "
            f"{_format_bytes(result.output_size_bytes):>14}"
        )


def build_report(
    results: list[BenchmarkResult],
    *,
    rows: int,
    repeats: int,
    warmups: int,
    seed: int,
) -> dict[str, Any]:
    """Build a reproducible machine-readable benchmark report."""
    return {
        "configuration": {
            "rows": rows,
            "repeats": repeats,
            "warmups": warmups,
            "seed": seed,
            "includes_parquet_io": False,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
        },
        "results": [result.as_dict() for result in results],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark in-memory synthetic event generation."
    )
    parser.add_argument(
        "--rows",
        type=positive_int,
        default=1_000_000,
        help="Rows generated per sample (default: 1,000,000)",
    )
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=5,
        help="Measured samples per generator (default: 5)",
    )
    parser.add_argument(
        "--warmups",
        type=nonnegative_int,
        default=1,
        help="Unmeasured warm-up samples per generator (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=nonnegative_int,
        default=42,
        help="Random seed used for every sample (default: 42)",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(BENCHMARK_CASES),
        dest="cases",
        help="Generator to benchmark; repeat to select multiple (default: all)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        dest="json_path",
        help="Optional path for a JSON benchmark report",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected_cases = args.cases or list(BENCHMARK_CASES)

    print(
        f"Benchmarking {args.rows:,} rows, {args.repeats} repeats, "
        f"{args.warmups} warm-ups..."
    )
    results = []
    for case_key in selected_cases:
        case = BENCHMARK_CASES[case_key]
        print(f"Running {case.label}...")
        results.append(
            run_benchmark(
                case,
                rows=args.rows,
                repeats=args.repeats,
                warmups=args.warmups,
                seed=args.seed,
            )
        )

    print_results(results)

    if args.json_path is not None:
        report = build_report(
            results,
            rows=args.rows,
            repeats=args.repeats,
            warmups=args.warmups,
            seed=args.seed,
        )
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote JSON report to {args.json_path}")


if __name__ == "__main__":
    main()
