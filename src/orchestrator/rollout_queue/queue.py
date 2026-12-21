from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from orchestrator.logging import get_logger
from orchestrator.rollout_queue.coordinator import PolicyVersionStore
from orchestrator.types import (
    MetricsSnapshot,
    PolicyVersion,
    QueueDecision,
    QueueEvent,
    RolloutRequest,
)

log = get_logger(__name__)


@dataclass
class QueueStats:
    submitted: int = 0
    enqueued: int = 0
    dropped_stale: int = 0
    reweighted: int = 0
    completed: int = 0
    failed: int = 0
    total_staleness: int = 0
    staleness_samples: int = 0

    def record_staleness(self, staleness: int) -> None:
        self.total_staleness += staleness
        self.staleness_samples += 1

    @property
    def avg_staleness(self) -> float:
        if self.staleness_samples == 0:
            return 0.0
        return self.total_staleness / self.staleness_samples


@dataclass
class RolloutQueue:
    """Bounded rollout queue with policy-version staleness control.

    - Backpressure: enqueue uses a bounded asyncio.Queue; callers can choose to await
      or use try_put for non-blocking submission.
    - Policy tagging: every request carries the policy version it was sampled from.
    - Stale handling: requests older than `max_staleness` are dropped; mildly stale
      requests are accepted but marked for reward reweighting.
    """

    maxsize: int
    max_staleness: int
    stale_reweight_factor: float
    policy_store: PolicyVersionStore | None = None
    _queue: asyncio.Queue[RolloutRequest] = field(init=False)
    _current_policy: PolicyVersion = field(default_factory=lambda: PolicyVersion(epoch=0))
    _stats: QueueStats = field(default_factory=QueueStats)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        self._queue = asyncio.Queue(maxsize=self.maxsize)

    @property
    def current_policy(self) -> PolicyVersion:
        return self.policy_store.current if self.policy_store is not None else self._current_policy

    @property
    def stats(self) -> QueueStats:
        return self._stats

    def qsize(self) -> int:
        return self._queue.qsize()

    async def set_policy_version(self, version: PolicyVersion) -> PolicyVersion:
        async with self._lock:
            if self.policy_store is not None:
                previous, _ = await self.policy_store.set(version)
                return previous
            previous = self._current_policy
            if version.epoch < previous.epoch:
                raise ValueError(
                    f"Policy version cannot go backwards ({previous.label} -> {version.label})"
                )
            self._current_policy = version
            log.info(
                "policy_version_updated",
                extra={"previous": previous.label, "current": version.label},
            )
            return previous

    async def bump_policy_version(self) -> tuple[PolicyVersion, PolicyVersion]:
        async with self._lock:
            if self.policy_store is not None:
                return await self.policy_store.advance()
            previous = self._current_policy
            self._current_policy = PolicyVersion(epoch=previous.epoch + 1)
            log.info(
                "policy_version_bumped",
                extra={"previous": previous.label, "current": self._current_policy.label},
            )
            return previous, self._current_policy

    def evaluate_staleness(self, request_policy: PolicyVersion) -> tuple[int, QueueDecision, float]:
        staleness = request_policy.staleness(self.current_policy)
        if staleness > self.max_staleness:
            return staleness, QueueDecision.DROPPED_STALE, 0.0
        if staleness > 0:
            # Linear decay: factor * (1 - staleness/(max_staleness+1)), floored.
            decay = 1.0 - (staleness / (self.max_staleness + 1))
            factor = max(self.stale_reweight_factor, min(1.0, decay))
            return staleness, QueueDecision.REWEIGHTED, factor
        return 0, QueueDecision.ENQUEUED, 1.0

    async def try_put(self, request: RolloutRequest) -> QueueEvent:
        """Non-blocking enqueue with staleness gating.

        Raises asyncio.QueueFull when the bounded queue is at capacity (backpressure).
        """
        async with self._lock:
            self._stats.submitted += 1
            staleness, decision, factor = self.evaluate_staleness(request.policy_version)
            self._stats.record_staleness(staleness)

            if decision == QueueDecision.DROPPED_STALE:
                self._stats.dropped_stale += 1
                event = QueueEvent(
                    rollout_id=request.rollout_id,
                    policy_version=request.policy_version,
                    decision=decision,
                    staleness=staleness,
                    reweight_factor=1.0,
                    reason=(
                        f"staleness {staleness} exceeds max_staleness {self.max_staleness} "
                        f"(current={self.current_policy.label})"
                    ),
                )
                log.warning(
                    "rollout_dropped_stale",
                    extra={
                        "rollout_id": request.rollout_id,
                        "policy_version": request.policy_version.label,
                        "current_policy": self.current_policy.label,
                        "staleness": staleness,
                    },
                )
                return event

            # Backpressure: bounded queue put_nowait raises QueueFull.
            self._queue.put_nowait(request)
            if decision == QueueDecision.REWEIGHTED:
                self._stats.reweighted += 1
            else:
                self._stats.enqueued += 1

            event = QueueEvent(
                rollout_id=request.rollout_id,
                policy_version=request.policy_version,
                decision=decision,
                staleness=staleness,
                reweight_factor=factor,
                reason=None,
            )
            log.info(
                "rollout_enqueued",
                extra={
                    "rollout_id": request.rollout_id,
                    "policy_version": request.policy_version.label,
                    "current_policy": self._current_policy.label,
                    "staleness": staleness,
                    "decision": decision.value,
                    "reweight_factor": factor,
                    "queue_depth": self._queue.qsize(),
                },
            )
            return event

    async def get(self, wait_seconds: float | None = None) -> RolloutRequest:
        if wait_seconds is None:
            return await self._queue.get()
        async with asyncio.timeout(wait_seconds):
            return await self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()

    def reweight_for_completion(self, submitted_policy: PolicyVersion) -> tuple[int, float]:
        """Recompute staleness at completion time.

        A rollout may become more stale while waiting in the queue; the reward is
        reweighted using the completion-time staleness.
        """
        staleness = submitted_policy.staleness(self.current_policy)
        if staleness <= 0:
            return 0, 1.0
        decay = 1.0 - (staleness / (self.max_staleness + 1))
        factor = max(self.stale_reweight_factor, min(1.0, decay))
        return staleness, factor

    async def mark_completed(self, *, failed: bool = False) -> None:
        async with self._lock:
            if failed:
                self._stats.failed += 1
            else:
                self._stats.completed += 1

    def snapshot(self, active_workers: int = 0) -> MetricsSnapshot:
        return MetricsSnapshot(
            current_policy_version=self.current_policy,
            queue_depth=self._queue.qsize(),
            queue_maxsize=self.maxsize,
            submitted=self._stats.submitted,
            enqueued=self._stats.enqueued,
            dropped_stale=self._stats.dropped_stale,
            reweighted=self._stats.reweighted,
            completed=self._stats.completed,
            failed=self._stats.failed,
            avg_staleness=self._stats.avg_staleness,
            active_workers=active_workers,
        )
