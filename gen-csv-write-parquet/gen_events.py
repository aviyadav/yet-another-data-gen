"""Compatibility entry point for the chunked Pandas generator."""

from event_generator.pandas_writer import generate_events_chunk, main

__all__ = ["generate_events_chunk", "main"]


if __name__ == "__main__":
    main()
