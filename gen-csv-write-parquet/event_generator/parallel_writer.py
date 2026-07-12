"""Multiprocess Polars Parquet writer."""

import argparse
import multiprocessing as mp
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from ._utils import atomic_output_path, nonnegative_int, positive_int
from .data import generate_event_arrays, validate_event_range


@dataclass(frozen=True, slots=True)
class PartitionTask:
    """Serializable input for one worker process."""

    start_id: int
    end_id: int
    output_path: str
    id_dtype_name: str
    seed: int


def partition_ranges(rows: int, workers: int) -> list[tuple[int, int]]:
    """Split rows into balanced, ordered, non-empty ranges."""
    if rows <= 0:
        raise ValueError("rows must be greater than zero")
    if workers <= 0:
        raise ValueError("workers must be greater than zero")

    partition_count = min(rows, workers)
    rows_per_partition, remainder = divmod(rows, partition_count)
    ranges: list[tuple[int, int]] = []
    start_id = 0

    for partition_index in range(partition_count):
        partition_size = rows_per_partition + (partition_index < remainder)
        end_id = start_id + partition_size
        ranges.append((start_id, end_id))
        start_id = end_id

    return ranges


def generate_events_frame(
    start_id: int,
    row_count: int,
    *,
    id_dtype: type[np.generic] = np.uint64,
    rng: np.random.Generator | None = None,
) -> pl.DataFrame:
    """Generate one uniform event batch as a Polars DataFrame."""
    events = generate_event_arrays(
        start_id,
        row_count,
        id_dtype=id_dtype,
        jitter_range=100,
        event_probabilities=None,
        rng=rng,
    )
    timestamps = pl.Series("timestamp", events.timestamps).dt.replace_time_zone("UTC")
    return pl.DataFrame(
        {
            "event_id": events.event_ids,
            "timestamp": timestamps,
            "user_id": events.user_ids,
            "event_type": events.event_types,
            "value": events.values,
        }
    )


def generate_partition(task: PartitionTask) -> str:
    """Generate and write one Polars partition in a worker process."""
    frame = generate_events_frame(
        task.start_id,
        task.end_id - task.start_id,
        id_dtype=np.dtype(task.id_dtype_name).type,
        rng=np.random.default_rng(task.seed),
    )
    frame.write_parquet(
        task.output_path,
        compression="snappy",
        statistics=False,
    )
    return task.output_path


def write_events_parallel(
    rows: int,
    output_path: Path,
    *,
    workers: int | None = None,
    seed: int | None = None,
    id_dtype: type[np.generic] = np.uint64,
) -> int:
    """Generate partition files concurrently and atomically merge them."""
    if rows <= 0:
        raise ValueError("rows must be greater than zero")
    requested_workers = workers if workers is not None else mp.cpu_count()
    if requested_workers <= 0:
        raise ValueError("workers must be greater than zero")
    validate_event_range(0, rows, id_dtype=id_dtype, jitter_range=100)

    ranges = partition_ranges(rows, requested_workers)
    worker_count = len(ranges)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seed_sequences = np.random.SeedSequence(seed).spawn(worker_count)
    child_seeds = [
        int(sequence.generate_state(1, dtype=np.uint64)[0])
        for sequence in seed_sequences
    ]

    with tempfile.TemporaryDirectory(
        dir=output_path.parent,
        prefix=".event-parts-",
    ) as temporary_directory:
        temporary_root = Path(temporary_directory)
        tasks = [
            PartitionTask(
                start_id=start_id,
                end_id=end_id,
                output_path=str(temporary_root / f"part_{index:06d}.parquet"),
                id_dtype_name=np.dtype(id_dtype).name,
                seed=child_seeds[index],
            )
            for index, (start_id, end_id) in enumerate(ranges)
        ]

        if worker_count == 1:
            partition_paths = [generate_partition(tasks[0])]
        else:
            with mp.Pool(processes=worker_count) as pool:
                partition_paths = pool.map(generate_partition, tasks)

        lazy_partitions = [pl.scan_parquet(path) for path in partition_paths]
        with atomic_output_path(output_path) as temporary_output:
            pl.concat(lazy_partitions, how="vertical").sink_parquet(
                temporary_output,
                compression="snappy",
                statistics=False,
            )

    return worker_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic event data with Polars and multiprocessing."
    )
    parser.add_argument(
        "--rows",
        type=positive_int,
        required=True,
        help="Total number of rows",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output Parquet file path",
    )
    parser.add_argument(
        "--workers",
        type=positive_int,
        default=None,
        help="Worker processes (default: CPU count)",
    )
    parser.add_argument(
        "--seed",
        type=nonnegative_int,
        default=None,
        help="Optional random seed for repeatable output",
    )
    return parser


def main(*, id_dtype: type[np.generic] = np.uint64) -> None:
    args = build_parser().parse_args()
    requested_workers = args.workers if args.workers is not None else mp.cpu_count()
    effective_workers = min(requested_workers, args.rows)
    print(f"Generating {args.rows:,} rows using {effective_workers} workers...")
    write_events_parallel(
        args.rows,
        args.out,
        workers=args.workers,
        seed=args.seed,
        id_dtype=id_dtype,
    )
    print(f"Successfully wrote {args.rows:,} rows to {args.out}")
