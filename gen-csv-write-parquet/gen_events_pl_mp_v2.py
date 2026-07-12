"""Compatibility entry point for the uint64 parallel generator."""

import multiprocessing as mp

import numpy as np

from event_generator.parallel_writer import generate_partition, main

__all__ = ["generate_partition", "main"]


if __name__ == "__main__":
    mp.freeze_support()
    main(id_dtype=np.uint64)
