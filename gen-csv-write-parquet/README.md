# Synthetic Event Parquet Generator

A collection of Python tools for generating large synthetic event datasets and writing them to Apache Parquet files. Shared generation logic lives in the `event_generator` package, with a chunked Pandas writer and parallel Polars writer for different workload sizes. A small DataFusion example demonstrates SQL-based generation.

Despite the repository name, the current scripts write Parquet directly; they do not generate intermediate CSV files.

## Generated schema

Each script produces the following columns:

| Column | Description |
| --- | --- |
| `event_id` | Sequential event identifier starting at `0` |
| `timestamp` | Timestamp near `2023-01-01`, with random jitter |
| `user_id` | Random user identifier from `1` to `49,999` |
| `event_type` | One of `page_view`, `click`, `add_to_cart`, `purchase`, or `logout` |
| `value` | Random floating-point value from `10.0` to `500.0` |

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/) (recommended)

The main runtime dependencies are NumPy, Pandas, Polars, PyArrow, and DataFusion 54 or newer. They are declared in `pyproject.toml` and locked in `uv.lock`.

Install the dependencies:

```sh
uv sync
```

## Architecture

The refactored code separates event generation from storage concerns:

1. `event_generator.data` validates ranges and generates backend-neutral NumPy arrays.
2. `event_generator.pandas_writer` converts those arrays to Pandas chunks and streams them to one Parquet file with PyArrow.
3. `event_generator.parallel_writer` distributes ranges across worker processes, writes Polars partitions, and lazily merges them.
4. `event_generator._utils` centralizes command-line integer validation and atomic output handling.
5. `examples.datafusion_generate_events` builds the same event shape with DataFusion SQL and writes it directly to Parquet.
6. The three top-level `gen_events*.py` files are thin compatibility wrappers, preserving the original commands while delegating to the package.

The writers create the destination parent directory and write to a temporary sibling file. The final path is replaced only after a successful write.

## CLI entry points

### `gen_events.py`

Compatibility entry point for `event_generator.pandas_writer`. It generates data in a single process, converts each batch to Pandas, and writes it incrementally with PyArrow. Chunked output keeps memory usage bounded and makes this the simplest implementation.

```sh
uv run python gen_events.py \
  --rows 10000000 \
  --out events.parquet \
  --chunk-size 1000000 \
  --seed 42
```

Arguments:

- `--rows`: total number of rows to generate (required)
- `--out`: destination Parquet file (required)
- `--chunk-size`: rows generated per chunk; defaults to `1,000,000`
- `--seed`: optional non-negative random seed for repeatable output

This version uses a weighted event distribution: 50% page views, 30% clicks, 10% add-to-cart events, 5% purchases, and 5% logouts.

### `gen_events_pl_mp.py`

Compatibility entry point for `event_generator.parallel_writer` using `uint32` event IDs. Each worker generates a range and writes a temporary Polars Parquet partition, after which Polars lazily combines the ordered partitions into the final Snappy-compressed output.

```sh
uv run python gen_events_pl_mp.py \
  --rows 10000000 \
  --out events.parquet \
  --workers 8 \
  --seed 42
```

Arguments:

- `--rows`: total number of rows to generate (required)
- `--out`: destination Parquet file (required)
- `--workers`: number of worker processes; defaults to the available CPU count
- `--seed`: optional non-negative random seed for repeatable output

The effective worker count is capped at the number of rows, and partitions are balanced across workers. Event types are selected uniformly in this implementation.

### `gen_events_pl_mp_v2.py`

Compatibility entry point for the same shared parallel writer using `uint64` event IDs. It has the same command-line interface as `gen_events_pl_mp.py`, but supports IDs beyond the approximately 4.29-billion limit of `uint32`.

```sh
uv run python gen_events_pl_mp_v2.py \
  --rows 10000000 \
  --out events.parquet \
  --workers 8 \
  --seed 42
```

For very large datasets, prefer this version to avoid overflowing 32-bit event IDs. Nanosecond timestamps currently limit generated IDs to dates representable through April 2262.

## Implementation comparison

| Script | DataFrame library | Execution | Event ID type | Event distribution |
| --- | --- | --- | --- | --- |
| `gen_events.py` | Pandas | Single process, chunked | `int64` | Weighted |
| `gen_events_pl_mp.py` | Polars | Multiprocessing | `uint32` | Uniform |
| `gen_events_pl_mp_v2.py` | Polars | Multiprocessing | `uint64` | Uniform |
| `examples/datafusion_generate_events.py` | DataFusion | SQL execution | `int64` | Weighted |

## DataFusion example

DataFusion can generate data using SQL, although it is primarily a query engine rather than a dedicated synthetic-data library. The example in `examples/datafusion_generate_events.py` creates the same five-column event shape used by the other generators.

The generation query:

1. Uses `range(0, $rows)` and `unnest` to produce sequential `int64` event IDs.
2. Uses `random()` to generate timestamp jitter, user IDs, and values.
3. Uses a SQL `CASE` expression to produce the weighted event distribution.
4. Converts Unix seconds to nanosecond-resolution UTC timestamps.
5. Remains lazy until DataFusion's native `write_parquet` operation executes it.

Run the example with its defaults of 1,000 rows and `datafusion_events.parquet`:

```sh
uv run python -m examples.datafusion_generate_events
```

Or provide an explicit row count and output path:

```sh
uv run python -m examples.datafusion_generate_events \
  --rows 10000 \
  --out datafusion_events.parquet
```

Arguments:

- `--rows`: number of rows to generate; defaults to `1,000`
- `--out`: output file; defaults to `datafusion_events.parquet`

The example creates missing parent directories, writes one Snappy-compressed Parquet file atomically, and then displays up to five rows from the saved file. Existing output is replaced only after generation succeeds.

This approach is useful when generation rules are naturally expressed as SQL or when generated data will immediately flow into DataFusion transformations. Unlike the NumPy-based generators, the example does not expose `--seed`: DataFusion's SQL `random()` call is unseeded, so repeated runs are nondeterministic.

## Project structure

```text
.
├── benchmarks/
│   └── benchmark_generation.py  # In-memory generation benchmark CLI
├── event_generator/
│   ├── __init__.py          # Public package exports
│   ├── data.py              # Shared NumPy generation and range validation
│   ├── pandas_writer.py     # Chunked Pandas/PyArrow writer and CLI
│   ├── parallel_writer.py   # Polars multiprocessing writer and CLI
│   └── _utils.py            # CLI validation and atomic-output helpers
├── examples/
│   └── datafusion_generate_events.py  # SQL-based DataFusion example
├── tests/
│   ├── test_benchmark_generation.py
│   ├── test_datafusion_example.py
│   └── test_event_generator.py
├── gen_events.py            # Backward-compatible Pandas entry point
├── gen_events_pl_mp.py      # Backward-compatible uint32 parallel entry point
├── gen_events_pl_mp_v2.py   # Backward-compatible uint64 parallel entry point
├── pyproject.toml           # Project metadata and dependencies
└── uv.lock                  # Reproducible dependency lockfile
```

## Using the package

The shared generator can also be imported without selecting a DataFrame backend:

```python
import numpy as np

from event_generator import generate_event_arrays

batch = generate_event_arrays(
    start_id=0,
    row_count=1_000,
    id_dtype=np.uint64,
    rng=np.random.default_rng(42),
)

print(batch.event_ids)
print(batch.timestamps)
```

`generate_event_arrays` returns an `EventArrays` dataclass containing NumPy arrays for every output column. The Pandas and Polars writers adapt this common representation to their respective storage pipelines.

## Benchmarking generation

Run the in-memory generation benchmark with:

```sh
uv run python -m benchmarks.benchmark_generation \
  --rows 1000000 \
  --repeats 5 \
  --warmups 1
```

The benchmark compares three production generation paths:

- `numpy`: shared backend-neutral `EventArrays` generation
- `pandas`: weighted event generation plus Pandas DataFrame construction
- `polars`: uniform event generation plus Polars DataFrame construction

The output reports median and minimum elapsed time, median-based rows per second, and the estimated size of the generated object. Parquet encoding, disk I/O, and multiprocessing are intentionally excluded so the results focus on in-memory generation.

Select one or more cases by repeating `--case`:

```sh
uv run python -m benchmarks.benchmark_generation \
  --rows 1000000 \
  --case numpy \
  --case polars
```

Save raw samples, calculated metrics, configuration, and environment versions as JSON:

```sh
uv run python -m benchmarks.benchmark_generation \
  --rows 1000000 \
  --json benchmark-results/generation.json
```

For useful comparisons, run benchmarks on an otherwise idle machine with the same row count, seed, dependency versions, and power settings. Reported object size is not peak process memory.

## Running tests

```sh
uv run python -m unittest discover -s tests -v
```

## Operational notes

- The NumPy/Pandas/Polars generators produce repeatable output when given `--seed` and the same arguments. The DataFusion example is nondeterministic because its SQL uses unseeded `random()`.
- Timestamp offsets are based on global event IDs, so each chunk or partition continues the same timeline. Random jitter can still make timestamps overlap or appear out of order.
- All writers store timestamps as nanosecond-resolution UTC values.
- Parallel runs use a unique, context-managed temporary partition directory, so multiple generators can safely run from the same working directory.
- Output is written to a temporary sibling file and atomically moved into place only after generation succeeds. A failed run therefore preserves an existing destination file.
- Parent directories for the output path are created automatically.
