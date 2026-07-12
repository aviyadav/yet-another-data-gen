import unittest

from benchmarks.benchmark_generation import (
    BENCHMARK_CASES,
    build_report,
    run_benchmark,
)


class GenerationBenchmarkTests(unittest.TestCase):
    def test_numpy_benchmark_produces_reportable_metrics(self) -> None:
        result = run_benchmark(
            BENCHMARK_CASES["numpy"],
            rows=10,
            repeats=2,
            warmups=0,
            seed=42,
        )
        report = build_report(
            [result],
            rows=10,
            repeats=2,
            warmups=0,
            seed=42,
        )

        self.assertEqual(len(result.samples_seconds), 2)
        self.assertGreater(result.rows_per_second, 0)
        self.assertGreater(result.output_size_bytes, 0)
        self.assertFalse(report["configuration"]["includes_parquet_io"])
        self.assertEqual(report["results"][0]["key"], "numpy")


if __name__ == "__main__":
    unittest.main()
