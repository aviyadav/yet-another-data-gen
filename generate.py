import argparse
import io
import json
import multiprocessing as mp
import pathlib
import random
import tempfile
from typing import Any

import arbalister.arrow as aa
import datafusion as dn
import datafusion.functions as dnf
import faker
import pyarrow as pa
import pyarrow.parquet as paq
from arbalister import file_format as ff

MAX_FAKE_ROWS = 100_000


def _widen_field(field: pa.Field) -> pa.Field:
    return (
        pa.field(field.name, pa.large_string())
        if pa.types.is_string(field.type)
        else field
    )


def widen(table: pa.Table) -> pa.Table:
    """Adapt Arrow schema for large files."""
    return table.cast(pa.schema([_widen_field(f) for f in table.schema]))


def _generate_chunk(num_rows: int) -> dict[str, list[Any]]:
    """Generate a chunk of fake data (for multiprocessing)."""
    gen = faker.Faker()
    return {
        "name": [gen.name() for _ in range(num_rows)],
        "address": [gen.address().replace("\n", ", ") for _ in range(num_rows)],
        "age": [gen.random_int(min=18, max=90) for _ in range(num_rows)],
        "id": [gen.uuid4() for _ in range(num_rows)],
        "email": [gen.email() for _ in range(num_rows)],
        "phone": [gen.phone_number() for _ in range(num_rows)],
        "company": [gen.company() for _ in range(num_rows)],
        "job": [gen.job() for _ in range(num_rows)],
        "date_of_birth": [gen.date_of_birth() for _ in range(num_rows)],
        "country": [gen.country() for _ in range(num_rows)],
        "city": [gen.city() for _ in range(num_rows)],
        "state": [gen.state() for _ in range(num_rows)],
        "postal_code": [gen.postcode() for _ in range(num_rows)],
        "latitude": [gen.latitude() for _ in range(num_rows)],
        "longitude": [gen.longitude() for _ in range(num_rows)],
    }


def generate_table(num_rows: int, use_multiprocessing: bool = True) -> pa.Table:
    """Generate a table with the given number of rows with fake data."""
    if num_rows > MAX_FAKE_ROWS:
        table = widen(
            generate_table(MAX_FAKE_ROWS, use_multiprocessing=use_multiprocessing)
        )
        n_repeat = num_rows // MAX_FAKE_ROWS
        large_table = pa.concat_tables([table] * n_repeat, promote_options="default")
        return large_table.slice(0, num_rows)

    # Use multiprocessing for larger datasets
    if use_multiprocessing and num_rows >= 10_000:
        num_workers = mp.cpu_count() - 2
        chunk_size = num_rows // num_workers
        chunks = [chunk_size] * num_workers
        # Handle remainder
        chunks[-1] += num_rows - sum(chunks)

        print(
            f"Generating {num_rows} rows using {num_workers} processes...", flush=True
        )
        with mp.Pool(num_workers) as pool:
            results = pool.map(_generate_chunk, chunks)

        # Combine results
        combined_data: dict[str, list[Any]] = {key: [] for key in results[0].keys()}
        for chunk_data in results:
            for key in combined_data:
                combined_data[key].extend(chunk_data[key])

        return pa.table(combined_data)
    else:
        # Single-threaded generation for small datasets
        data = _generate_chunk(num_rows)
        return pa.table(data)


def _generate_coordinate_table_slice(
    row_start: int, row_end: int, num_cols: int, ctx: dn.SessionContext | None = None
) -> pa.Table:
    """Generate a slice of a coordinate table."""
    if ctx is None:
        ctx = dn.SessionContext()

    row_idx: pa.Array = pa.array(range(row_start, row_end), type=pa.int64())
    table = pa.table({"row": row_idx})
    table = (
        ctx.from_arrow(table)
        .with_columns(
            *[
                dnf.concat(
                    dn.lit("("),  # type: ignore[no-untyped-call]
                    dnf.col("row"),
                    dn.lit(f", {j})"),  # type: ignore[no-untyped-call]
                ).alias(f"col_{j}")
                for j in range(num_cols)
            ]
        )
        .drop("row")
        .to_arrow_table()
    )
    return widen(table)


def _generate_coordinate_chunk_to_file(args: tuple[int, int, int, str]) -> str:
    """Generate a coordinate table chunk and write to temp file (for multiprocessing).

    Returns path to temporary parquet file to avoid memory transfer issues.
    """
    row_start, row_end, num_cols, temp_dir = args
    table = _generate_coordinate_table_slice(row_start, row_end, num_cols, ctx=None)

    # Write to temporary file instead of transferring via memory
    temp_file = tempfile.NamedTemporaryFile(
        mode="wb", suffix=".parquet", dir=temp_dir, delete=False
    )
    temp_path = temp_file.name
    temp_file.close()

    paq.write_table(table, temp_path)
    return temp_path


def _sink_coordinate_table(
    num_rows: int,
    num_cols: int,
    writer: paq.ParquetWriter,
    ctx: dn.SessionContext,
    chunk_size: int = 100_000,
    use_multiprocessing: bool = True,
) -> None:
    if use_multiprocessing:
        # Process multiple chunks in parallel
        num_workers = mp.cpu_count()
        batch_size = chunk_size * num_workers

        for batch_start in range(0, num_rows, batch_size):
            batch_end = min(batch_start + batch_size, num_rows)
            print(
                f"Generating rows {batch_start} to {batch_end} using {num_workers} processes...",
                flush=True,
            )

            # Create temporary directory for chunk files
            with tempfile.TemporaryDirectory() as temp_dir:
                # Create chunk arguments
                chunk_args = []
                for row_start in range(batch_start, batch_end, chunk_size):
                    row_end = min(row_start + chunk_size, batch_end)
                    chunk_args.append((row_start, row_end, num_cols, temp_dir))

                # Generate chunks in parallel, writing to temp files
                with mp.Pool(num_workers) as pool:
                    for temp_path in pool.imap(
                        _generate_coordinate_chunk_to_file, chunk_args
                    ):
                        # Read from temp file and write to main output
                        table = paq.read_table(temp_path)
                        writer.write(table)
                        # Clean up temp file
                        pathlib.Path(temp_path).unlink()
    else:
        # Sequential processing
        for row_start in range(0, num_rows, chunk_size):
            print(f"Generating {row_start}", flush=True)
            row_end = min(row_start + chunk_size, num_rows)
            table = _generate_coordinate_table_slice(
                row_start, row_end, num_cols=num_cols, ctx=ctx
            )
            writer.write(table)


def sink_coordinate_table(
    num_rows: int,
    num_cols: int,
    path: pathlib.Path,
    chunk_size: int = 100_000,
    use_multiprocessing: bool = True,
) -> None:
    """Write iteratively a table where each cell has its coordinates."""
    assert ff.FileFormat.from_filename(path) == ff.FileFormat.Parquet
    print("Initializing session context", flush=True)
    ctx = dn.SessionContext()
    print("Generating schema", flush=True)
    schema = _generate_coordinate_table_slice(0, 1, num_cols=num_cols, ctx=ctx).schema
    writer = paq.ParquetWriter(path, schema)
    _sink_coordinate_table(
        num_rows=num_rows,
        num_cols=num_cols,
        writer=writer,
        ctx=ctx,
        chunk_size=chunk_size,
        use_multiprocessing=use_multiprocessing,
    )
    writer.close()


def configure_command_single(cmd: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Configure single subcommand CLI options."""
    cmd.add_argument(
        "--output-file", "-o", type=pathlib.Path, required=True, help="Output file path"
    )
    cmd.add_argument(
        "--output-type",
        "-t",
        choices=[t.name.lower() for t in ff.FileFormat] + ["json"],
        default=None,
        help="Output file type",
    )
    cmd.add_argument(
        "--num-rows", type=int, default=1000, help="Number of rows to generate"
    )
    cmd.add_argument(
        "--no-multiprocessing", action="store_true", help="Disable multiprocessing"
    )
    return cmd


def configure_command_batch(cmd: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Configure batch subcommand CLI options."""
    cmd.add_argument(
        "--output-file",
        "-o",
        type=pathlib.Path,
        action="append",
        help="Output file path",
        default=[],
    )
    cmd.add_argument(
        "--num-rows", type=int, default=1000, help="Number of rows to generate"
    )
    cmd.add_argument(
        "--no-multiprocessing", action="store_true", help="Disable multiprocessing"
    )
    return cmd


def configure_command_coordinate(
    cmd: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Configure coordinate subcommand CLI options."""
    cmd.add_argument(
        "--output-file",
        "-o",
        type=pathlib.Path,
        required=True,
        help="Output file path, must be parquet.",
    )
    cmd.add_argument(
        "--num-rows", type=int, default=1_000_000, help="Number of rows to generate"
    )
    cmd.add_argument(
        "--num-cols", type=int, default=1000, help="Number of columns to generate"
    )
    cmd.add_argument("--chunk-size", type=int, default=100_000, help="Rows per chunk")
    cmd.add_argument(
        "--no-multiprocessing", action="store_true", help="Disable multiprocessing"
    )
    return cmd


def configure_argparse() -> argparse.ArgumentParser:
    """Configure CLI options."""
    parser = argparse.ArgumentParser(description="Generate a table and write to file.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cmd_one = subparsers.add_parser(
        "single", help="Generate a single table and write to file."
    )
    configure_command_single(cmd_one)

    cmd_batch = subparsers.add_parser(
        "batch", help="Generate a multiple tables with the same data."
    )
    configure_command_batch(cmd_batch)

    cmd_batch = subparsers.add_parser(
        "coordinate", help="Generate a coordinate table file."
    )
    configure_command_coordinate(cmd_batch)

    return parser


def shuffle_table(table: pa.Table, seed: int | None = None) -> pa.Table:
    """Shuffle the rows and columns of a table."""
    rnd = random.Random(seed)
    row_indices = pa.array(
        rnd.sample(range(table.num_rows), table.num_rows), type=pa.int64()
    )
    col_order = rnd.sample(table.column_names, len(table.column_names))
    return table.select(col_order).take(row_indices)


def save_table_json(table: pa.Table, path: pathlib.Path) -> None:
    """Save a table to JSON file."""
    data = table.to_pydict()
    # Convert non-serializable types
    for key, values in data.items():
        data[key] = [
            str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v
            for v in values
        ]

    path.parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def save_table(
    table: pa.Table, path: pathlib.Path, file_type: ff.FileFormat | str
) -> None:
    """Save a table to file with the given file type."""
    path.parent.mkdir(exist_ok=True, parents=True)

    if file_type == "json":
        save_table_json(table, path)
    else:
        write_table = aa.get_table_writer(file_type)
        write_table(table, str(path))


def main() -> None:
    """Generate data file."""
    parser = configure_argparse()
    args = parser.parse_args()

    match args.command:
        case "single":
            use_mp = not args.no_multiprocessing
            table = generate_table(args.num_rows, use_multiprocessing=use_mp)

            # Determine file type
            if args.output_type == "json":
                file_type = "json"
            elif args.output_type:
                file_type = next(
                    (
                        type
                        for type in ff.FileFormat
                        if type.name.lower() == args.output_type
                    ),
                    None,
                )
            else:
                # Try to detect from filename
                if args.output_file.suffix.lower() == ".json":
                    file_type = "json"
                else:
                    file_type = ff.FileFormat.from_filename(args.output_file)

            save_table(shuffle_table(table), args.output_file, file_type)
        case "batch":
            use_mp = not args.no_multiprocessing
            table = generate_table(args.num_rows, use_multiprocessing=use_mp)

            for path in args.output_file:
                if path.suffix.lower() == ".json":
                    file_type = "json"
                else:
                    file_type = ff.FileFormat.from_filename(path)
                save_table(shuffle_table(table), path, file_type)
        case "coordinate":
            use_mp = not args.no_multiprocessing
            sink_coordinate_table(
                num_rows=args.num_rows,
                num_cols=args.num_cols,
                path=args.output_file,
                chunk_size=args.chunk_size,
                use_multiprocessing=use_mp,
            )


if __name__ == "__main__":
    main()
