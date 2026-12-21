from __future__ import annotations

import asyncio

import pytest

from orchestrator.rollout_queue.queue import RolloutQueue
from orchestrator.types import PolicyVersion, QueueDecision, RolloutRequest


def _req(rollout_id: str, epoch: int, task: str = "sum") -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rollout_id,
        prompt="add 2 and 3",
        task=task,
        policy_version=PolicyVersion(epoch=epoch),
    )


@pytest.mark.asyncio
async def test_enqueue_accepts_current_policy() -> None:
    q = RolloutQueue(maxsize=2, max_staleness=2, stale_reweight_factor=0.2)
    event = await q.try_put(_req("r1", 0))
    assert event.decision == QueueDecision.ENQUEUED
    assert event.staleness == 0
    assert event.reweight_factor == 1.0
    assert q.qsize() == 1
    snap = q.snapshot()
    assert snap.enqueued == 1
    assert snap.dropped_stale == 0


@pytest.mark.asyncio
async def test_stale_rollout_is_reweighted() -> None:
    q = RolloutQueue(maxsize=2, max_staleness=2, stale_reweight_factor=0.2)
    await q.bump_policy_version()  # pi_1
    event = await q.try_put(_req("r1", 0))
    assert event.decision == QueueDecision.REWEIGHTED
    assert event.staleness == 1
    assert 0.2 <= event.reweight_factor <= 1.0
    snap = q.snapshot()
    assert snap.reweighted == 1


@pytest.mark.asyncio
async def test_too_stale_rollout_is_dropped() -> None:
    q = RolloutQueue(maxsize=2, max_staleness=1, stale_reweight_factor=0.2)
    await q.set_policy_version(PolicyVersion(epoch=3))
    event = await q.try_put(_req("r1", 0))
    assert event.decision == QueueDecision.DROPPED_STALE
    assert event.staleness == 3
    assert q.qsize() == 0
    snap = q.snapshot()
    assert snap.dropped_stale == 1


@pytest.mark.asyncio
async def test_backpressure_when_queue_full() -> None:
    q = RolloutQueue(maxsize=1, max_staleness=2, stale_reweight_factor=0.2)
    await q.try_put(_req("r1", 0))
    with pytest.raises(asyncio.QueueFull):
        await q.try_put(_req("r2", 0))


@pytest.mark.asyncio
async def test_completion_time_reweight_uses_current_policy() -> None:
    q = RolloutQueue(maxsize=2, max_staleness=2, stale_reweight_factor=0.2)
    event = await q.try_put(_req("r1", 0))
    assert event.decision == QueueDecision.ENQUEUED
    # Policy advances while rollout is in-flight.
    await q.bump_policy_version()
    await q.bump_policy_version()
    staleness, factor = q.reweight_for_completion(PolicyVersion(epoch=0))
    assert staleness == 2
    assert 0.0 < factor <= 1.0
