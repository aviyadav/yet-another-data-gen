import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from examples.datafusion_generate_events import (
    create_context,
    generate_events,
    write_events,
)


class DataFusionExampleTests(unittest.TestCase):
    def test_query_generates_expected_event_shape_and_ranges(self) -> None:
        table = (
            generate_events(create_context(), 25).sort_by("event_id").to_arrow_table()
        )

        self.assertEqual(table.num_rows, 25)
        self.assertEqual(
            table.column_names,
            ["event_id", "timestamp", "user_id", "event_type", "value"],
        )
        self.assertEqual(table.column("event_id").to_pylist(), list(range(25)))
        self.assertEqual(
            str(table.schema.field("timestamp").type), "timestamp[ns, tz=+00:00]"
        )
        self.assertTrue(
            all(1 <= value < 50_000 for value in table.column("user_id").to_pylist())
        )
        self.assertTrue(
            all(10.0 <= value < 500.0 for value in table.column("value").to_pylist())
        )

    def test_writer_creates_single_parquet_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "events.parquet"
            write_events(10, output_path)
            table = pq.read_table(output_path)

            self.assertTrue(output_path.is_file())
            self.assertEqual(table.num_rows, 10)


if __name__ == "__main__":
    unittest.main()
