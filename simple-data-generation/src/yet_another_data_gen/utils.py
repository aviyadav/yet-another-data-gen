"""Utility helpers for yet-another-data-gen: schema widening, table shuffling,
and file-type resolution."""

import pathlib
import random

import pyarrow as pa
from arbalister import file_format as ff


def widen(table: pa.Table) -> pa.Table:
    """Adapt Arrow schema for large files by widening string columns.

    Casts every ``pa.string()`` column to ``pa.large_string()`` so that
    Parquet writers can handle very wide or very long tables without
    hitting the 2 GB string-column limit.
    """
    widened_fields = [_widen_field(f) for f in table.schema]
    return table.cast(pa.schema(widened_fields))


def _widen_field(field: pa.Field) -> pa.Field:
    if pa.types.is_string(field.type):
        return pa.field(field.name, pa.large_string())
    return field


def shuffle_table(table: pa.Table, seed: int | None = None) -> pa.Table:
    """Shuffle both the rows and the columns of *table*.

    Parameters
    ----------
    table:
        The table to shuffle in-place (logically — a new table is returned).
    seed:
        Optional seed for deterministic shuffling.

    Returns
    -------
    pa.Table
        A new table with rows and columns randomly reordered.
    """
    rnd = random.Random(seed)
    row_indices = pa.array(
        rnd.sample(range(table.num_rows), table.num_rows), type=pa.int64()
    )
    col_order = rnd.sample(table.column_names, len(table.column_names))
    return table.select(col_order).take(row_indices)


def resolve_file_type(
    output_type: str | None,
    path: pathlib.Path,
) -> str | ff.FileFormat:
    """Resolve the file type from an explicit ``--output-type`` flag
    and/or the output file extension.

    Parameters
    ----------
    output_type:
        Value of ``--output-type`` (may be *None*).
    path:
        Output file path whose suffix is used as a fallback.

    Returns
    -------
    str | ff.FileFormat
        ``"json"`` for JSON output, or a :class:`~arbalister.file_format.FileFormat`
        enum member for all other formats.
    """
    if output_type == "json":
        return "json"

    if output_type is not None:
        # Convert the string choice back to the FileFormat enum.
        for fmt in ff.FileFormat:
            if fmt.name.lower() == output_type:
                return fmt
        # Should never be reached (argparse validates choices).
        return output_type  # type: ignore[return-value]

    if path.suffix.lower() == ".json":
        return "json"

    return ff.FileFormat.from_filename(path)
