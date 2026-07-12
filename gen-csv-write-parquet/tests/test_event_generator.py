import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from event_generator.data import (
    BASE_TIMESTAMP,
    generate_event_arrays,
    validate_event_range,
)
from event_generator.pandas_writer import write_events
from event_generator.parallel_writer import (
    generate_events_frame,
    partition_ranges,
    write_events_parallel,
)


class EventDataTests(unittest.TestCase):
    def test_generation_uses_global_ids_for_timestamps(self) -> None:
        events = generate_event_arrays(
            5,
            3,
            id_dtype=np.uint32,
            jitter_range=1,
            rng=np.random.default_rng(123),
        )

        np.testing.assert_array_equal(events.event_ids, [5, 6, 7])
        np.testing.assert_array_equal(
            events.timestamps,
            BASE_TIMESTAMP + np.array([5, 6, 7], dtype="timedelta64[s]"),
        )

    def test_seeded_generation_is_repeatable(self) -> None:
        first = generate_event_arrays(0, 10, rng=np.random.default_rng(42))
        second = generate_event_arrays(0, 10, rng=np.random.default_rng(42))

        np.testing.assert_array_equal(first.user_ids, second.user_ids)
        np.testing.assert_array_equal(first.event_types, second.event_types)
        np.testing.assert_array_equal(first.values, second.values)

    def test_uint32_overflow_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "capacity of uint32"):
            validate_event_range(
                0,
                2**32 + 1,
                id_dtype=np.uint32,
                jitter_range=100,
            )


class PartitionTests(unittest.TestCase):
    def test_ranges_are_balanced_and_cap_worker_count(self) -> None:
        self.assertEqual(partition_ranges(10, 3), [(0, 4), (4, 7), (7, 10)])
        self.assertEqual(partition_ranges(3, 8), [(0, 1), (1, 2), (2, 3)])

    def test_polars_generation_is_available_without_file_io(self) -> None:
        frame = generate_events_frame(
            0,
            5,
            id_dtype=np.uint64,
            rng=np.random.default_rng(42),
        )

        self.assertEqual(frame.shape, (5, 5))
        self.assertEqual(str(frame.schema["event_id"]), "UInt64")
        self.assertEqual(
            str(frame.schema["timestamp"]), "Datetime(time_unit='ns', time_zone='UTC')"
        )


class WriterTests(unittest.TestCase):
    def test_chunked_writer_creates_expected_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "events.parquet"
            write_events(7, output_path, chunk_size=3, seed=7)
            table = pq.read_table(output_path)

            self.assertEqual(table.num_rows, 7)
            self.assertEqual(
                table.column_names,
                ["event_id", "timestamp", "user_id", "event_type", "value"],
            )
            self.assertEqual(
                str(table.schema.field("timestamp").type), "timestamp[ns, tz=UTC]"
            )

    def test_single_worker_polars_writer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "events.parquet"
            workers_used = write_events_parallel(
                5,
                output_path,
                workers=1,
                seed=7,
                id_dtype=np.uint64,
            )
            table = pq.read_table(output_path)

            self.assertEqual(workers_used, 1)
            self.assertEqual(table.num_rows, 5)
            self.assertEqual(str(table.schema.field("event_id").type), "uint64")
            self.assertEqual(
                str(table.schema.field("timestamp").type), "timestamp[ns, tz=UTC]"
            )


if __name__ == "__main__":
    unittest.main()
