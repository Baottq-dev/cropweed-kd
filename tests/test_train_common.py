"""Shared training parts: seeded sample order and augmentation, time budget, fp32 evaluation."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cropweed_kd.train.precision import PrecisionError, strict_fp32  # noqa: E402
from cropweed_kd.train.sampler import (  # noqa: E402
    EpochSampler,
    SeededMapDataset,
    epoch_order,
    sample_seed,
    seeded,
)
from cropweed_kd.train.time_budget import BudgetExceeded, TimeBudget  # noqa: E402


def test_every_image_once_per_epoch_in_a_seeded_order():
    stream = list(itertools.islice(iter(EpochSampler(7, seed=3)), 21))
    for epoch in range(3):
        chunk = stream[7 * epoch : 7 * (epoch + 1)]
        assert {e for e, _ in chunk} == {epoch}
        assert sorted(i for _, i in chunk) == list(range(7))
        assert [i for _, i in chunk] == epoch_order(7, 3, epoch)
    assert epoch_order(7, 3, 0) != epoch_order(7, 3, 1)
    assert epoch_order(7, 3, 0) != epoch_order(7, 4, 0)
    assert list(itertools.islice(iter(EpochSampler(7, 3, start_epoch=2)), 7)) == stream[14:]


def test_sample_seed_depends_on_all_three_numbers():
    seeds = {sample_seed(s, e, i) for s in range(3) for e in range(3) for i in range(3)}
    assert len(seeds) == 27
    assert sample_seed(1, 2, 3) == sample_seed(1, 2, 3)


def test_seeded_fixes_and_restores_the_global_generators():
    random.seed(0)
    np.random.seed(0)  # noqa: NPY002
    torch.manual_seed(0)
    expected = (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: NPY002
    random.seed(0)
    np.random.seed(0)  # noqa: NPY002
    torch.manual_seed(0)
    with seeded(123):
        inside = (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: NPY002
    after = (random.random(), np.random.rand(), torch.rand(1).item())  # noqa: NPY002
    assert after == expected
    with seeded(123):
        assert (random.random(), np.random.rand(), torch.rand(1).item()) == inside  # noqa: NPY002


def test_mapped_sample_depends_only_on_seed_epoch_and_index():
    def mapper(item: int) -> tuple[int, float, float]:  # draws like a framework's augmentation
        return item, float(np.random.uniform()), float(torch.rand(1))  # noqa: NPY002

    data = SeededMapDataset(list(range(10)), mapper, seed=5)
    forward = [data[(1, i)] for i in range(10)]
    np.random.seed(99)  # noqa: NPY002  (another worker's history)
    backward = [data[(1, i)] for i in reversed(range(10))][::-1]
    assert forward == backward
    assert data[(2, 0)] != data[(1, 0)]
    assert SeededMapDataset(list(range(10)), mapper, seed=6)[(1, 0)] != data[(1, 0)]


def test_mapper_may_not_drop_samples():
    data = SeededMapDataset([1], lambda item: None, seed=0)
    with pytest.raises(RuntimeError, match="dropped"):
        data[(0, 0)]


def test_strict_fp32_turns_off_tf32_and_restores():
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    with strict_fp32() as flags:
        assert flags["float32_matmul_precision"] == "highest"
        assert flags["cudnn_allow_tf32"] is False
        assert flags["cuda_matmul_allow_tf32"] is False
    assert torch.get_float32_matmul_precision() == "high"
    assert torch.backends.cudnn.allow_tf32 is True
    torch.set_float32_matmul_precision("highest")


def test_strict_fp32_refuses_autocast():
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(PrecisionError):
        with strict_fp32():
            pass


def test_time_budget_forecast_and_stop():
    budget = TimeBudget(limit_s=1000, total_steps=1000, warmup_steps=100, started=0.0)
    for step in range(1, 101):
        budget.step_done(step, now=float(step))  # 1 s per step
    assert budget.check(50, evals_left=0, now=50.0) is None  # still warming up
    assert budget.forecast(100, evals_left=0, now=100.0) == pytest.approx(1000.0)
    budget.eval_done(30.0)
    assert budget.forecast(100, evals_left=2, now=100.0) == pytest.approx(1060.0)
    with pytest.raises(BudgetExceeded, match="over the budget"):
        budget.check(100, evals_left=2, now=100.0)
    fine = TimeBudget(limit_s=2000, total_steps=1000, warmup_steps=100, started=0.0)
    for step in range(1, 101):
        fine.step_done(step, now=float(step))
    assert fine.check(100, evals_left=2, now=100.0) == pytest.approx(1000.0)
