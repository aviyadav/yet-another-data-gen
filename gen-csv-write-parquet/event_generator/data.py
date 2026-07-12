"""Backend-neutral synthetic event generation."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

EVENT_TYPES = (
    "page_view",
    "click",
    "add_to_cart",
    "purchase",
    "logout",
)
WEIGHTED_EVENT_PROBABILITIES = (0.50, 0.30, 0.10, 0.05, 0.05)
BASE_TIMESTAMP = np.datetime64("2023-01-01T00:00:00", "ns")
_MAX_TIMESTAMP = np.datetime64("2262-04-11T23:47:16", "s")
MAX_TIMESTAMP_OFFSET_SECONDS = int(
    (_MAX_TIMESTAMP - BASE_TIMESTAMP.astype("datetime64[s]")) / np.timedelta64(1, "s")
)
_SUPPORTED_ID_DTYPES = {
    np.dtype(np.int64),
    np.dtype(np.uint32),
    np.dtype(np.uint64),
}


@dataclass(frozen=True, slots=True)
class EventArrays:
    """NumPy arrays that make up one generated event batch."""

    event_ids: npt.NDArray[np.generic]
    timestamps: npt.NDArray[np.datetime64]
    user_ids: npt.NDArray[np.uint32]
    event_types: npt.NDArray[np.str_]
    values: npt.NDArray[np.float64]


def validate_event_range(
    start_id: int,
    row_count: int,
    *,
    id_dtype: type[np.generic],
    jitter_range: int,
) -> None:
    """Validate that IDs and nanosecond timestamps can represent a batch."""
    if start_id < 0:
        raise ValueError("start_id must be non-negative")
    if row_count < 0:
        raise ValueError("row_count must be non-negative")
    if jitter_range <= 0:
        raise ValueError("jitter_range must be positive")

    normalized_dtype = np.dtype(id_dtype)
    if normalized_dtype not in _SUPPORTED_ID_DTYPES:
        raise ValueError(f"unsupported event ID dtype: {normalized_dtype}")
    if row_count == 0:
        return

    final_id = start_id + row_count - 1
    if final_id > np.iinfo(normalized_dtype).max:
        raise ValueError(f"event IDs exceed the capacity of {normalized_dtype.name}")

    max_timestamp_offset = final_id + jitter_range - 1
    if max_timestamp_offset > MAX_TIMESTAMP_OFFSET_SECONDS:
        raise ValueError("generated timestamps exceed the nanosecond timestamp range")


def generate_event_arrays(
    start_id: int,
    row_count: int,
    *,
    id_dtype: type[np.generic] = np.int64,
    jitter_range: int = 10,
    event_probabilities: tuple[float, ...] | None = WEIGHTED_EVENT_PROBABILITIES,
    rng: np.random.Generator | None = None,
) -> EventArrays:
    """Generate one event batch without depending on a DataFrame library."""
    validate_event_range(
        start_id,
        row_count,
        id_dtype=id_dtype,
        jitter_range=jitter_range,
    )

    if event_probabilities is not None:
        if len(event_probabilities) != len(EVENT_TYPES):
            raise ValueError("event probabilities must match the event type count")
        if not np.isclose(sum(event_probabilities), 1.0):
            raise ValueError("event probabilities must sum to 1")

    generator = rng if rng is not None else np.random.default_rng()
    end_id = start_id + row_count
    event_ids = np.arange(start_id, end_id, dtype=id_dtype)
    timestamp_seconds = np.arange(start_id, end_id, dtype=np.int64)
    jitter = generator.integers(0, jitter_range, size=row_count, dtype=np.int64)
    timestamps = BASE_TIMESTAMP + (timestamp_seconds + jitter).astype("timedelta64[s]")
    user_ids = generator.integers(
        1,
        50_000,
        size=row_count,
        dtype=np.uint32,
    )
    event_types = generator.choice(
        EVENT_TYPES,
        size=row_count,
        p=event_probabilities,
    )
    values = generator.uniform(10.0, 500.0, size=row_count)

    return EventArrays(
        event_ids=event_ids,
        timestamps=timestamps,
        user_ids=user_ids,
        event_types=event_types,
        values=values,
    )
