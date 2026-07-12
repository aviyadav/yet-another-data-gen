"""Synthetic event generation and Parquet writers."""

from .data import EVENT_TYPES, EventArrays, generate_event_arrays

__all__ = ["EVENT_TYPES", "EventArrays", "generate_event_arrays"]
