# yet-another-data-gen

A high-performance synthetic data generator built on [PyArrow](https://arrow.apache.org/docs/python/), [DataFusion](https://datafusion.apache.org/), and [Faker](https://faker.readthedocs.io/). Generate fake profile tables or massive coordinate-grid datasets — to Parquet, CSV, or JSON — with parallel multiprocessing for scale.

## Requirements

- Python **3.14+**
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

## Quick start

```bash
# Clone and install in editable mode
uv sync

# All three entry points are equivalent:
yet-another-data-gen single -o output.parquet --num-rows 5000
uv run python -m yet_another_data_gen single -o output.parquet --num-rows 5000
uv run generate.py single -o output.parquet --num-rows 5000
```

The `generate.py` wrapper works without `uv sync` — it auto-adds `src/` to `sys.path`.

## Package structure

```
simple-data-generation/
├── generate.py                        # Backward-compatible thin wrapper
├── pyproject.toml                     # Build config + console-script entry point
├── README.md
├── run-cmds                           # Quick-reference command cheat-sheet
├── uv.lock
└── src/
    └── yet_another_data_gen/
        ├── __init__.py                # Public API re-exports
        ├── __main__.py                # python -m yet_another_data_gen
        ├── cli.py                     # Argparse + main() dispatch
        ├── generators.py              # Fake-profile & coordinate-table generation
        ├── io.py                      # Table I/O (Parquet / CSV / JSON)
        └── utils.py                   # Schema widening, shuffling, file-type resolution
```

## Commands

### `single` — one table, one file

Generates a table of realistic fake profile data and writes it to a single output file.

```
yet-another-data-gen single -o <path> [--num-rows N] [--output-type TYPE] [--no-multiprocessing]
```

| Option | Default | Description |
|---|---|---|
| `-o`, `--output-file` | *(required)* | Output file path |
| `--num-rows` | `1000` | Number of rows to generate |
| `-t`, `--output-type` | inferred from extension | `parquet`, `csv`, `json`, or any format arbalister supports |
| `--no-multiprocessing` | `false` | Force single-threaded generation |

**Generated columns:** `name`, `address`, `age`, `id` (UUID), `email`, `phone`, `company`, `job`, `date_of_birth`, `country`, `city`, `state`, `postal_code`, `latitude`, `longitude`.

For datasets larger than 100 000 rows the base table is repeated (`math.ceil`, not integer division) and sliced — using Faker's randomness ceiling while keeping generation fast and row counts exact.

### `batch` — one table, multiple files

Generates the same fake profile data once and writes independently shuffled copies to multiple output files.

```
yet-another-data-gen batch -o file1.parquet -o file2.csv -o file3.json --num-rows 1000
```

| Option | Default | Description |
|---|---|---|
| `-o`, `--output-file` | *(repeatable, required)* | Output file paths (any mix of formats) |
| `--num-rows` | `1000` | Number of rows in each file |
| `--no-multiprocessing` | `false` | Force single-threaded generation |

### `coordinate` — massive coordinate-grid tables

Generates a table where every cell contains its own `(row, col)` coordinate string (e.g. `"(42, 7)"`). Designed for stress-testing and benchmarking with large, wide tables. **Parquet output only.**

```
yet-another-data-gen coordinate -o coordinates.parquet --num-rows 10_000_000 --num-cols 1000 --chunk-size 100_000
```

| Option | Default | Description |
|---|---|---|
| `-o`, `--output-file` | *(required)* | Parquet output file path |
| `--num-rows` | `1_000_000` | Total rows to generate |
| `--num-cols` | `1000` | Number of coordinate columns (`col_0` … `col_N-1`) |
| `--chunk-size` | `100_000` | Rows per chunk (tune for memory) |
| `--no-multiprocessing` | `false` | Force single-threaded generation |

## Multiprocessing

| Generator | Threshold | Workers | Strategy |
|---|---|---|---|
| Fake profiles | ≥ 10 000 rows | `max(1, cpu_count - 2)` | Split rows across workers with `pool.map` |
| Coordinate tables | always (when enabled) | `max(1, cpu_count)` | Parallel chunk batches via `pool.imap_unordered` |

Key improvements over the original single-file version:

- The worker pool is created **once** and reused across all coordinate batches (was previously re-created per batch).
- `imap_unordered` streams chunks into the Parquet writer as each worker finishes, reducing wall-clock time.
- Worker count is guarded with `max(1, …)` so single-core machines don't crash.
- Temporary chunk files use `unlink(missing_ok=True)` for robust cleanup.

## Programmatic use

```python
from yet_another_data_gen import generate_table, save_table, shuffle_table
from arbalister.file_format import FileFormat

# Generate 5 000 fake profiles
table = generate_table(5000, use_multiprocessing=True)

# Write to Parquet (shuffling rows and columns for randomness)
save_table(shuffle_table(table), "output.parquet", FileFormat.Parquet)

# Coordinate grid — streaming write (no in-memory explosion)
from yet_another_data_gen import sink_coordinate_table
sink_coordinate_table(
    num_rows=1_000_000, num_cols=500,
    path="coords.parquet", chunk_size=100_000,
)
```

## Design decisions (code-review notes)

- **Data-driven field generation** — the 15 fake-profile columns are defined in a `FAKE_FIELD_GENERATORS: dict[str, Callable]` registry. Each callable is a module-level function (not a lambda) so `multiprocessing` can pickle it. Adding a column is a one-line change.
- **File-type resolution** (`resolve_file_type`) is extracted into a shared utility so the `single` and `batch` commands don't duplicate the JSON-vs-enum logic.
- **`sink_coordinate_table` raises `ValueError`** on non-Parquet paths instead of the previous bare `assert`.
- **`from __future__ import annotations`** in `cli.py` keeps type annotations lazy, avoiding import-time overhead from `pathlib.Path` etc.

## Dependencies

| Package | Purpose |
|---|---|
| [pyarrow](https://pypi.org/project/pyarrow/) ≥ 23.0 | In-memory columnar tables, Parquet I/O |
| [datafusion](https://pypi.org/project/datafusion/) ≥ 51.0 | SQL/DataFrame engine for coordinate generation |
| [faker](https://pypi.org/project/faker/) ≥ 40.4 | Realistic fake data (names, addresses, …) |
| [arbalister](https://pypi.org/project/arbalister/) ≥ 0.2.1 | Multi-format table writing (CSV, Parquet, IPC, …) |
| [jupyterlab](https://pypi.org/project/jupyterlab/) ≥ 4.5 | Optional — interactive data exploration |

## License

MIT
