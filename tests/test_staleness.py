from __future__ import annotations

import asyncio

import pytest

from orchestrator.inference.policy import DeterministicPolicySimulator
from orchestrator.inference.worker import RolloutWorkerPool, WorkerConfig
from orchestrator.reward.verifier import RewardVerifier
from orchestrator.rollout_queue.coordinator import PolicyVersionStore, RolloutCoordinator
from orchestrator.rollout_queue.queue import RolloutQueue
from orchestrator.sandbox.manager import SandboxResult, SandboxSpec
from orchestrator.types import (
    PolicyVersion,
    RewardResult,
    RolloutPhase,
    RolloutRequest,
    RolloutResult,
    RolloutStatus,
)


class FakeSandboxManager:
    """CPU-only stand-in: every tool call deterministically produces the answer."""

    def run(self, spec: SandboxSpec) -> SandboxResult:
        assert spec.command is not None
        return SandboxResult(
            exit_code=0,
            stdout="5\n",
            stderr="",
            timed_out=False,
            duration_ms=1,
            container_id="fake",
        )


def _request(rollout_id: str = "r1", epoch: int = 0) -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rollout_id,
        prompt="add 2 and 3",
        task="sum",
        policy_version=PolicyVersion(epoch=epoch),
    )


def _result(rollout_id: str, epoch: int) -> RolloutResult:
    return RolloutResult(
        rollout_id=rollout_id,
        status=RolloutStatus.SUCCEEDED,
        submitted_policy_version=PolicyVersion(epoch=epoch),
        completed_policy_version=PolicyVersion(epoch=epoch),
        staleness=0,
        reweight_factor=1.0,
        reward=RewardResult(
            rollout_id=rollout_id, score=1.0, passed=True, verified_in_fresh_sandbox=True
        ),
    )


async def _wait_for_result(worker: RolloutWorkerPool, rollout_id: str) -> RolloutResult:
    for _ in range(400):
        result = await worker.get_result(rollout_id)
        if result is not None:
            return result
        await asyncio.sleep(0.005)
    raise AssertionError(f"rollout {rollout_id} did not complete")


@pytest.mark.asyncio
async def test_policy_version_store_is_monotonic() -> None:
    store = PolicyVersionStore()
    assert store.current.label == "pi_0"

    previous, current = await store.advance()
    assert previous.label == "pi_0"
    assert current.label == "pi_1"

    with pytest.raises(ValueError, match="cannot go backwards"):
        await store.set(PolicyVersion(epoch=0))


@pytest.mark.asyncio
async def test_mid_rollout_policy_update_is_tagged_per_turn() -> None:
    store = PolicyVersionStore()
    coordinator = RolloutCoordinator(
        policy_store=store,
        maxsize=8,
        max_staleness_lag=2,
        stale_reweight_factor=0.5,
    )

    async def bump_after_first_turn(turn_index: int) -> None:
        if turn_index == 0:
            await coordinator.bump_policy_version()

    policy = DeterministicPolicySimulator(
        turn_latency_seconds=0.001,
        on_turn=bump_after_first_turn,
    )
    queue = RolloutQueue(
        maxsize=8,
        max_staleness=2,
        stale_reweight_factor=0.5,
        policy_store=store,
    )
    sandbox = FakeSandboxManager()
    worker = RolloutWorkerPool(
        queue=queue,
        coordinator=coordinator,
        policy=policy,
        sandbox_manager=sandbox,
        reward_verifier=RewardVerifier(sandbox_manager=sandbox),
        config=WorkerConfig(
            poll_seconds=0.001,
            max_turns=4,
            turn_latency_seconds=0.001,
        ),
        num_workers=1,
    )

    await worker.start()
    try:
        await queue.try_put(_request())
        result = await _wait_for_result(worker, "r1")
    finally:
        await worker.stop()

    assert result.trajectory is not None
    assert [turn.phase for turn in result.trajectory.turns] == [
        RolloutPhase.THINK,
        RolloutPhase.EXECUTE_TOOL_IN_SANDBOX,
        RolloutPhase.OBSERVE,
        RolloutPhase.SUBMIT_PATCH,
    ]
    assert [turn.policy_version.epoch for turn in result.trajectory.turns] == [0, 1, 1, 1]
    assert result.submitted_policy_version.label == "pi_0"
    assert result.completed_policy_version.label == "pi_1"
    assert result.staleness == 1
    assert 0.0 < result.importance_weight < 1.0
    assert result.reward is not None
    assert result.reward.passed is True


@pytest.mark.asyncio
async def test_policy_update_evicts_stale_rollouts_and_weights_partial_skew() -> None:
    coordinator = RolloutCoordinator(
        maxsize=8,
        max_staleness_lag=2,
        stale_reweight_factor=0.5,
    )

    assert await coordinator.try_publish(_result("r0", 0)) is True
    await coordinator.bump_policy_version()  # pi_1
    assert await coordinator.try_publish(_result("r1", 1)) is True
    await coordinator.bump_policy_version()  # pi_2

    mid = {item.rollout_id: item for item in await coordinator.completed_results()}
    assert mid["r0"].staleness == 2
    assert mid["r0"].importance_weight == pytest.approx(0.5)
    assert mid["r1"].staleness == 1
    assert mid["r1"].importance_weight == pytest.approx(2.0 / 3.0)

    await coordinator.bump_policy_version()  # pi_3: r0 is now too stale

    remaining = await coordinator.completed_results()
    assert [item.rollout_id for item in remaining] == ["r1"]
    assert remaining[0].staleness == 2
    assert remaining[0].importance_weight == pytest.approx(0.5)
    assert remaining[0].reweight_factor == pytest.approx(0.5)
    assert remaining[0].reward is not None
    assert remaining[0].reward.score == pytest.approx(0.5)

    snapshot = coordinator.snapshot()
    assert coordinator.last_evicted == ("r0",)
    assert snapshot.dropped_stale_count == 1
    assert snapshot.queue_depth == 1
    assert snapshot.avg_staleness_lag > 0.0


@pytest.mark.asyncio
async def test_completed_queue_backpressure_is_recorded() -> None:
    coordinator = RolloutCoordinator(maxsize=1, max_staleness_lag=2)

    assert await coordinator.try_publish(_result("r1", 0)) is True
    assert await coordinator.try_publish(_result("r2", 0)) is False

    snapshot = coordinator.snapshot()
    assert snapshot.backpressure_count == 1
    assert snapshot.queue_depth == 1
    assert snapshot.queue_maxsize == 1
