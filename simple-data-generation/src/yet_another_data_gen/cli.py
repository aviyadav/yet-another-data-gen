"""CLI: argument parsing and the ``main`` entry point."""

from __future__ import annotations

import argparse
import pathlib

from arbalister import file_format as ff

from yet_another_data_gen.generators import generate_table, sink_coordinate_table
from yet_another_data_gen.io import save_table
from yet_another_data_gen.utils import resolve_file_type, shuffle_table


def _add_common_output_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--no-multiprocessing",
        action="store_true",
        help="Disable multiprocessing (useful for small datasets).",
    )


def _configure_single(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--output-file", "-o",
        type=pathlib.Path,
        required=True,
        help="Output file path.",
    )
    cmd.add_argument(
        "--output-type", "-t",
        choices=[t.name.lower() for t in ff.FileFormat] + ["json"],
        default=None,
        help="Output file type (inferred from extension when omitted).",
    )
    cmd.add_argument(
        "--num-rows",
        type=int,
        default=1000,
        help="Number of rows to generate.",
    )
    _add_common_output_args(cmd)


def _configure_batch(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--output-file", "-o",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Output file path (repeatable).",
    )
    cmd.add_argument(
        "--num-rows",
        type=int,
        default=1000,
        help="Number of rows to generate per file.",
    )
    _add_common_output_args(cmd)


def _configure_coordinate(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--output-file", "-o",
        type=pathlib.Path,
        required=True,
        help="Output file path (must be Parquet).",
    )
    cmd.add_argument(
        "--num-rows",
        type=int,
        default=1_000_000,
        help="Number of rows to generate.",
    )
    cmd.add_argument(
        "--num-cols",
        type=int,
        default=1000,
        help="Number of coordinate columns.",
    )
    cmd.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per chunk (tune for memory).",
    )
    _add_common_output_args(cmd)


def configure_argparse() -> argparse.ArgumentParser:
    """Build the top-level argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic tables and write them to file."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    cmd_single = subparsers.add_parser(
        "single", help="Generate one table of fake profile data."
    )
    _configure_single(cmd_single)

    cmd_batch = subparsers.add_parser(
        "batch", help="Write the same fake data to multiple files."
    )
    _configure_batch(cmd_batch)

    cmd_coord = subparsers.add_parser(
        "coordinate", help="Generate a coordinate-grid table (Parquet only)."
    )
    _configure_coordinate(cmd_coord)

    return parser


def main() -> None:
    """Entry point for the ``yet-another-data-gen`` CLI."""
    parser = configure_argparse()
    args = parser.parse_args()

    use_mp = not args.no_multiprocessing

    match args.command:
        case "single":
            table = generate_table(args.num_rows, use_multiprocessing=use_mp)
            file_type = resolve_file_type(args.output_type, args.output_file)
            save_table(shuffle_table(table), args.output_file, file_type)

        case "batch":
            table = generate_table(args.num_rows, use_multiprocessing=use_mp)
            for path in args.output_file:
                file_type = resolve_file_type(None, path)
                save_table(shuffle_table(table), path, file_type)

        case "coordinate":
            sink_coordinate_table(
                num_rows=args.num_rows,
                num_cols=args.num_cols,
                path=args.output_file,
                chunk_size=args.chunk_size,
                use_multiprocessing=use_mp,
            )
