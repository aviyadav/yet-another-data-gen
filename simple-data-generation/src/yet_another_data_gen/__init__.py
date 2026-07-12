"""yet-another-data-gen — high-performance synthetic data generation.

Public API re-exports for programmatic use.
"""

from yet_another_data_gen.generators import generate_table, sink_coordinate_table
from yet_another_data_gen.io import save_table, save_table_json
from yet_another_data_gen.utils import resolve_file_type, shuffle_table, widen

__all__ = [
    "generate_table",
    "save_table",
    "save_table_json",
    "shuffle_table",
    "sink_coordinate_table",
    "resolve_file_type",
    "widen",
]
