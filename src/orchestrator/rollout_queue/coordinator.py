from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace

from orchestrator.logging import get_logger
from orchestrator.types import PolicyVersion, RolloutResult

log = get_logger(__name__)


@dataclass
class PolicyVersionStore:
    """Async-safe monotonic policy version counter (pi_0, pi_1, ...)."""

    _current: PolicyVersion = field(default_factory=lambda: PolicyVersion(epoch=0))
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def current(self) -> PolicyVersion:
        return self._current

    async def advance(self) -> tuple[PolicyVersion, PolicyVersion]:
        async with self._lock:
            previous = self._current
            self._current = PolicyVersion(epoch=previous.epoch + 1)
            log.info(
                "policy_version_advanced",
                extra={"previous": previous.label, "current": self._current.label},
            )
            return previous, self._current

    async def set(self, version: PolicyVersion) -> tuple[PolicyVersion, PolicyVersion]:
        async with self._lock:
            previous = self._current
            if version.epoch < previous.epoch:
                raise ValueError(
                    f"Policy version cannot go backwards ({previous.label} -> {version.label})"
                )
            self._current = version
            log.info(
                "policy_version_set",
                extra={"previous": previous.label, "current": version.label},
            )
            return previous, version


@dataclass
class CoordinatorMetrics:
    queue_depth: int = 0
    queue_maxsize: int = 0
    dropped_stale_count: int = 0
    backpressure_count: int = 0
    reweighted_count: int = 0
    published_count: int = 0
    consumed_count: int = 0
    avg_staleness_lag: float = 0.0
    _total_staleness: int = field(default=0, repr=False)
    _staleness_samples: int = field(default=0, repr=False)

    def record_lag(self, lag: int) -> None:
        self._total_staleness += lag
        self._staleness_samples += 1
        self.avg_staleness_lag = self._total_staleness / self._staleness_samples


def _weighted_result(
    result: RolloutResult,
    current: PolicyVersion,
    lag: int,
    weight: float,
) -> RolloutResult:
    """Apply an importance-sampling weight without compounding prior reweights."""
    reward = result.reward
    if reward is not None:
        reward = reward.model_copy(
            update={
                "score": (1.0 if reward.passed else 0.0) * weight,
                "details": {
                    **reward.details,
                    "importance_weight": weight,
                    "staleness_lag": lag,
                    "completed_policy_version": current.label,
                },
            }
        )
    return result.model_copy(
        update={
            "completed_policy_version": current,
            "staleness": lag,
            "reweight_factor": weight,
            "importance_weight": weight,
            "reward": reward,
        }
    )


@dataclass
class RolloutCoordinator:
    """Trainer-facing boundary for completed rollouts and policy-version skew.

    Rollout workers publish completed trajectories into a bounded ``asyncio.Queue``.
    The trainer advances the policy version; on each advance the coordinator evicts
    rollouts older than ``max_staleness_lag`` and recomputes importance-sampling
    weights for the partially stale rollouts that remain.
    """

    policy_store: PolicyVersionStore = field(default_factory=PolicyVersionStore)
    maxsize: int = 128
    max_staleness_lag: int = 2
    stale_reweight_factor: float = 0.2
    _completed: asyncio.Queue[RolloutResult] = field(init=False)
    _queue_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _metrics: CoordinatorMetrics = field(default_factory=CoordinatorMetrics)
    last_evicted: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.maxsize < 1:
            raise ValueError("maxsize must be positive")
        if self.max_staleness_lag < 0:
            raise ValueError("max_staleness_lag cannot be negative")
        if not 0.0 < self.stale_reweight_factor <= 1.0:
            raise ValueError("stale_reweight_factor must be in (0, 1]")
        self._completed = asyncio.Queue(maxsize=self.maxsize)
        self._metrics.queue_maxsize = self.maxsize

    @property
    def current_policy(self) -> PolicyVersion:
        return self.policy_store.current

    @property
    def metrics(self) -> CoordinatorMetrics:
        return self._metrics

    def staleness_lag(self, version: PolicyVersion) -> int:
        return version.staleness(self.current_policy)

    def staleness_weight(
        self, version: PolicyVersion, current: PolicyVersion | None = None
    ) -> tuple[int, float]:
        """Return (lag, IS weight); a zero weight means the rollout is evicted."""
        current = current or self.current_policy
        lag = version.staleness(current)
        if lag > self.max_staleness_lag:
            return lag, 0.0
        if lag <= 0:
            return 0, 1.0
        decay = 1.0 - (lag / (self.max_staleness_lag + 1))
        return lag, max(self.stale_reweight_factor, decay)

    async def try_publish(self, result: RolloutResult) -> bool:
        """Publish a completed rollout; False means dropped by staleness or backpressure."""
        lag, weight = self.staleness_weight(result.submitted_policy_version)
        async with self._queue_lock:
            if weight == 0.0:
                self._metrics.dropped_stale_count += 1
                self._metrics.record_lag(lag)
                return False
            try:
                self._completed.put_nowait(
                    _weighted_result(result, self.current_policy, lag, weight)
                )
            except asyncio.QueueFull:
                self._metrics.backpressure_count += 1
                self._metrics.record_lag(lag)
                return False
            self._metrics.published_count += 1
            self._metrics.record_lag(lag)
            if weight < 1.0:
                self._metrics.reweighted_count += 1
            self._metrics.queue_depth = self._completed.qsize()
            return True

    async def next_completed(self, wait_seconds: float | None = None) -> RolloutResult | None:
        if wait_seconds is None:
            result = await self._completed.get()
        else:
            async with asyncio.timeout(wait_seconds):
                result = await self._completed.get()
        async with self._queue_lock:
            self._metrics.consumed_count += 1
            self._metrics.queue_depth = self._completed.qsize()
        self._completed.task_done()
        return result

    async def completed_results(self) -> list[RolloutResult]:
        """Inspect queued results without consuming them."""
        async with self._queue_lock:
            results = self._drain_locked()
            for result in results:
                self._completed.put_nowait(result)
            return results

    async def bump_policy_version(self) -> tuple[PolicyVersion, PolicyVersion]:
        async with self._queue_lock:
            previous, current = await self.policy_store.advance()
            self._reweight_queued_locked(current)
            return previous, current

    async def set_policy_version(
        self, version: PolicyVersion
    ) -> tuple[PolicyVersion, PolicyVersion]:
        async with self._queue_lock:
            previous, current = await self.policy_store.set(version)
            self._reweight_queued_locked(current)
            return previous, current

    def snapshot(self) -> CoordinatorMetrics:
        return replace(self._metrics, queue_depth=self._completed.qsize())

    def _drain_locked(self) -> list[RolloutResult]:
        results: list[RolloutResult] = []
        for _ in range(self._completed.qsize()):
            results.append(self._completed.get_nowait())
            self._completed.task_done()
        return results

    def _reweight_queued_locked(self, current: PolicyVersion) -> None:
        evicted: list[str] = []
        survivors: list[RolloutResult] = []
        for result in self._drain_locked():
            lag, weight = self.staleness_weight(result.submitted_policy_version, current)
            self._metrics.record_lag(lag)
            if weight == 0.0:
                evicted.append(result.rollout_id)
                self._metrics.dropped_stale_count += 1
                log.info(
                    "stale_rollout_evicted",
                    extra={
                        "rollout_id": result.rollout_id,
                        "policy_version": result.submitted_policy_version.label,
                        "current": current.label,
                        "staleness_lag": lag,
                    },
                )
                continue
            weighted = _weighted_result(result, current, lag, weight)
            if weight < 1.0:
                self._metrics.reweighted_count += 1
            survivors.append(weighted)
        for result in survivors:
            self._completed.put_nowait(result)
        self.last_evicted = tuple(evicted)
        self._metrics.queue_depth = self._completed.qsize()
