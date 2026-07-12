"""Chunked Pandas and PyArrow Parquet writer."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ._utils import atomic_output_path, nonnegative_int, positive_int
from .data import generate_event_arrays, validate_event_range


def generate_events_chunk(
    offset: int,
    chunk_size: int,
    *,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate one weighted event batch as a Pandas DataFrame."""
    events = generate_event_arrays(
        offset,
        chunk_size,
        id_dtype=np.int64,
        jitter_range=10,
        rng=rng,
    )
    return pd.DataFrame(
        {
            "event_id": events.event_ids,
            "timestamp": pd.to_datetime(events.timestamps, utc=True),
            "user_id": events.user_ids,
            "event_type": events.event_types,
            "value": events.values,
        }
    )


def write_events(
    rows: int,
    output_path: Path,
    *,
    chunk_size: int = 1_000_000,
    seed: int | None = None,
) -> None:
    """Generate events in bounded-memory chunks and atomically write Parquet."""
    if rows <= 0:
        raise ValueError("rows must be greater than zero")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    validate_event_range(0, rows, id_dtype=np.int64, jitter_range=10)

    rng = np.random.default_rng(seed)
    rows_generated = 0
    chunks_generated = 0

    with atomic_output_path(output_path) as temporary_path:
        writer: pq.ParquetWriter | None = None
        try:
            while rows_generated < rows:
                current_chunk_size = min(chunk_size, rows - rows_generated)
                frame = generate_events_chunk(
                    rows_generated,
                    current_chunk_size,
                    rng=rng,
                )
                table = pa.Table.from_pandas(frame, preserve_index=False)

                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary_path,
                        table.schema,
                        compression="snappy",
                    )
                writer.write_table(table)

                rows_generated += current_chunk_size
                chunks_generated += 1
                if chunks_generated % 10 == 0 or rows_generated == rows:
                    print(f"Generated {rows_generated:,} / {rows:,} rows...")
        finally:
            if writer is not None:
                writer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic event data with Pandas and PyArrow."
    )
    parser.add_argument(
        "--rows",
        type=positive_int,
        required=True,
        help="Number of rows to generate",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output Parquet file path",
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=1_000_000,
        help="Rows per chunk (default: 1,000,000)",
    )
    parser.add_argument(
        "--seed",
        type=nonnegative_int,
        default=None,
        help="Optional random seed for repeatable output",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(f"Generating {args.rows:,} rows to {args.out}...")
    write_events(
        args.rows,
        args.out,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    print("Done.")
