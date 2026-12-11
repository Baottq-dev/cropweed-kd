"""Sample order and augmentation randomness that depend only on (seed, epoch, image index).

Frameworks such as detectron2 draw augmentation parameters from the process-wide random
generators, so what an image gets depends on which data-loader worker handled it and on what
that worker did before. Here the order of every epoch comes from (seed, epoch), and each sample
is mapped inside ``seeded(sample_seed(seed, epoch, index))``. The same image in the same epoch
then gets the same augmentation whatever the number of workers (ADR-0006).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def sample_seed(seed: int, epoch: int, index: int) -> int:
    """A 32-bit seed for one sample, from (seed, epoch, index) only."""
    return int(np.random.SeedSequence([seed, epoch, index]).generate_state(1)[0])


def epoch_order(size: int, seed: int, epoch: int) -> list[int]:
    """The order in which the images of one epoch are visited."""
    return [int(i) for i in np.random.default_rng([seed, epoch]).permutation(size)]


class EpochSampler(Sampler[tuple[int, int]]):
    """Endless stream of ``(epoch, index)``: every image once per epoch, in a seeded order."""

    def __init__(self, size: int, seed: int, start_epoch: int = 0) -> None:
        if size <= 0:
            raise ValueError("the dataset is empty")
        self.size = size
        self.seed = seed
        self.start_epoch = start_epoch

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch = self.start_epoch
        while True:
            for index in epoch_order(self.size, self.seed, epoch):
                yield epoch, index
            epoch += 1


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed Python's, NumPy's and torch's global generators, and restore them afterwards.

    The legacy global NumPy generator is the point: it is what the frameworks' augmentations use.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002
    torch_state = torch.random.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)  # noqa: NPY002
        torch.random.set_rng_state(torch_state)


class SeededMapDataset(Dataset[Any]):
    """Applies a framework's mapper to item ``index`` inside ``seeded(sample_seed(seed, epoch, index))``.

    Indexed by the ``(epoch, index)`` pairs of ``EpochSampler``. The mapper itself is the
    framework's own, unchanged; only the random numbers it draws are fixed.
    """

    def __init__(self, items: Sequence[Any], mapper: Callable[[Any], Any], seed: int) -> None:
        self.items = items
        self.mapper = mapper
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key: tuple[int, int]) -> Any:
        epoch, index = key
        with seeded(sample_seed(self.seed, epoch, index)):
            out = self.mapper(self.items[index])
        if out is None:
            raise RuntimeError(f"the mapper dropped item {index}; every training image must be usable")
        return out
