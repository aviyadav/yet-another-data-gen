"""Generate a small synthetic event dataset with DataFusion SQL."""

import argparse
from pathlib import Path

from datafusion import (
    DataFrame,
    DataFrameWriteOptions,
    SessionConfig,
    SessionContext,
)

from event_generator._utils import atomic_output_path, positive_int

EVENTS_SQL = """
WITH ids AS (
    SELECT CAST(unnest(range(0, $rows)) AS BIGINT) AS event_id
),
randomized AS (
    SELECT
        event_id,
        random() AS jitter_roll,
        random() AS user_roll,
        random() AS event_roll,
        random() AS value_roll
    FROM ids
)
SELECT
    event_id,
    to_timestamp(
        CAST(1672531200 + event_id + floor(jitter_roll * 10) AS BIGINT)
    ) AS timestamp,
    CAST(floor(user_roll * 49999) + 1 AS BIGINT) AS user_id,
    CASE
        WHEN event_roll < 0.50 THEN 'page_view'
        WHEN event_roll < 0.80 THEN 'click'
        WHEN event_roll < 0.90 THEN 'add_to_cart'
        WHEN event_roll < 0.95 THEN 'purchase'
        ELSE 'logout'
    END AS event_type,
    10.0 + value_roll * 490.0 AS value
FROM randomized
"""


def create_context() -> SessionContext:
    """Create a DataFusion session configured for UTC timestamps."""
    config = SessionConfig().set("datafusion.execution.time_zone", "+00:00")
    return SessionContext(config)


def generate_events(context: SessionContext, rows: int) -> DataFrame:
    """Build a lazy DataFusion DataFrame containing synthetic events."""
    if rows <= 0:
        raise ValueError("rows must be greater than zero")
    return context.sql(EVENTS_SQL, rows=rows)


def write_events(rows: int, output_path: Path) -> None:
    """Execute the generation query and atomically write one Parquet file."""
    context = create_context()
    events = generate_events(context, rows)
    write_options = DataFrameWriteOptions(single_file_output=True)

    with atomic_output_path(output_path) as temporary_path:
        temporary_path.unlink()
        events.write_parquet(
            temporary_path,
            compression="snappy",
            write_options=write_options,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic event data with DataFusion SQL."
    )
    parser.add_argument(
        "--rows",
        type=positive_int,
        default=1_000,
        help="Number of rows to generate (default: 1,000)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("datafusion_events.parquet"),
        help="Output Parquet path (default: datafusion_events.parquet)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    write_events(args.rows, args.out)

    print(f"Wrote {args.rows:,} rows to {args.out}")
    print("Preview:")
    context = create_context()
    context.read_parquet(args.out).sort_by("event_id").show(min(args.rows, 5))


if __name__ == "__main__":
    main()
