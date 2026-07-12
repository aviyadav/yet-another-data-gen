"""Table I/O: write PyArrow tables to Parquet, CSV, JSON, and other formats."""

import json
import pathlib

import arbalister.arrow as aa
import pyarrow as pa
from arbalister import file_format as ff


def save_table(
    table: pa.Table, path: pathlib.Path, file_type: ff.FileFormat | str
) -> None:
    """Save a table to *path* using the format specified by *file_type*.

    Parameters
    ----------
    table:
        The PyArrow table to persist.
    path:
        Destination file path.  Parent directories are created if needed.
    file_type:
        Either ``"json"`` or an :class:`~arbalister.file_format.FileFormat` member
        (e.g. ``FileFormat.Parquet``, ``FileFormat.Csv``).
    """
    path.parent.mkdir(exist_ok=True, parents=True)

    if file_type == "json":
        save_table_json(table, path)
    else:
        write_fn = aa.get_table_writer(file_type)
        write_fn(table, str(path))


def save_table_json(table: pa.Table, path: pathlib.Path) -> None:
    """Save a table as a JSON file.

    Non-serialisable values (dates, UUIDs, …) are coerced to strings so
    that :func:`json.dump` always succeeds.
    """
    data = table.to_pydict()
    for key, values in data.items():
        data[key] = [
            str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v
            for v in values
        ]

    path.parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
