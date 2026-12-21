from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass

from orchestrator.inference.policy import (
    DeterministicPolicySimulator,
    PolicyDecision,
    RemoteOpenAIClient,
    RolloutPolicy,
    build_rollout_policy,
)
from orchestrator.logging import get_logger
from orchestrator.reward.verifier import RewardVerifier
from orchestrator.rollout_queue.coordinator import RolloutCoordinator
from orchestrator.rollout_queue.queue import RolloutQueue
from orchestrator.sandbox.manager import SandboxManager, SandboxSpec
from orchestrator.types import (
    RolloutPhase,
    RolloutRequest,
    RolloutResult,
    RolloutStatus,
    Trajectory,
    Turn,
)

log = get_logger(__name__)


@dataclass
class WorkerConfig:
    poll_seconds: float = 0.1
    max_turns: int = 4
    turn_latency_seconds: float = 0.01
    sandbox_image: str = "python:3.12-slim"
    sandbox_runtime: str | None = None
    sandbox_timeout_seconds: int = 3
    sandbox_memory_mb: int = 128
    sandbox_cpu_quota: int = 50_000
    sandbox_network_enabled: bool = False
    sandbox_workdir: str = "/tmp"


class RolloutWorkerPool:
    """Disaggregated rollout workers separated from the trainer control plane.

    Workers generate multi-turn coding rollouts with a CPU-only simulator (or an
    optional remote policy client), execute tool calls in ephemeral sandboxes, and
    publish completed rollouts to the coordinator's bounded trainer queue. The
    policy version is read at the start of every turn, so a trainer update during
    a rollout is reflected in later turn tags.
    """

    def __init__(  # noqa: PLR0913 - config grouped via keyword-only parameters
        self,
        *,
        queue: RolloutQueue,
        coordinator: RolloutCoordinator,
        policy: RolloutPolicy,
        sandbox_manager: SandboxManager,
        reward_verifier: RewardVerifier,
        config: WorkerConfig,
        num_workers: int = 2,
    ) -> None:
        self._queue = queue
        self._coordinator = coordinator
        self._policy = policy
        self._sandbox_manager = sandbox_manager
        self._reward_verifier = reward_verifier
        self._config = config
        self._num_workers = num_workers
        self._tasks: list[asyncio.Task[None]] = []
        self._stop = asyncio.Event()
        self._active = 0
        self._active_lock = asyncio.Lock()
        self._results: dict[str, RolloutResult] = {}
        self._results_lock = asyncio.Lock()

    @property
    def active_workers(self) -> int:
        return self._active

    async def start(self) -> None:
        if self._tasks:
            return
        self._stop.clear()
        for i in range(self._num_workers):
            self._tasks.append(asyncio.create_task(self._run_worker(i), name=f"rollout-worker-{i}"))
        log.info("worker_pool_started", extra={"num_workers": self._num_workers})

    async def stop(self) -> None:
        self._stop.set()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        log.info("worker_pool_stopped")

    async def results(self) -> dict[str, RolloutResult]:
        async with self._results_lock:
            return dict(self._results)

    async def get_result(self, rollout_id: str) -> RolloutResult | None:
        async with self._results_lock:
            return self._results.get(rollout_id)

    async def _run_worker(self, worker_id: int) -> None:
        while not self._stop.is_set():
            try:
                request = await self._queue.get(wait_seconds=self._config.poll_seconds)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            async with self._active_lock:
                self._active += 1
            try:
                result = await self._process_request(worker_id, request)
                async with self._results_lock:
                    self._results[request.rollout_id] = result
                await self._coordinator.try_publish(result)
                await self._queue.mark_completed(failed=result.status != RolloutStatus.SUCCEEDED)
            except Exception as exc:
                log.exception(
                    "worker_request_failed",
                    extra={"worker_id": worker_id, "rollout_id": request.rollout_id},
                )
                failure = RolloutResult(
                    rollout_id=request.rollout_id,
                    status=RolloutStatus.FAILED,
                    submitted_policy_version=request.policy_version,
                    completed_policy_version=self._coordinator.current_policy,
                    staleness=self._coordinator.staleness_lag(request.policy_version),
                    reweight_factor=1.0,
                    importance_weight=1.0,
                    error=str(exc),
                )
                async with self._results_lock:
                    self._results[request.rollout_id] = failure
                await self._queue.mark_completed(failed=True)
            finally:
                async with self._active_lock:
                    self._active -= 1
                self._queue.task_done()

    async def _process_request(self, worker_id: int, request: RolloutRequest) -> RolloutResult:
        log.info(
            "rollout_started",
            extra={
                "worker_id": worker_id,
                "rollout_id": request.rollout_id,
                "policy_version": request.policy_version.label,
                "task": request.task,
            },
        )
        trajectory = Trajectory(
            rollout_id=request.rollout_id, policy_version=request.policy_version
        )
        observation = request.prompt
        final_answer: str | None = None

        for turn_index in range(self._config.max_turns):
            # Capture the active policy BEFORE generation: a trainer update that
            # lands during this turn must be visible on the following turn.
            policy_version = self._coordinator.current_policy
            decision: PolicyDecision = await self._policy.decide(
                request,
                turn_index=turn_index,
                observation=observation,
            )
            tool_result: str | None = None
            if decision.tool_call is not None and decision.tool_call.name == "python":
                code = str(decision.tool_call.arguments.get("code", ""))
                tool_result = await asyncio.to_thread(self._execute_tool_code, request, code)
                observation = tool_result
            elif decision.tool_call is not None:
                tool_result = f"unsupported tool: {decision.tool_call.name}"
                observation = tool_result

            turn_observation = (
                request.prompt if decision.phase == RolloutPhase.THINK else observation
            )
            turn = Turn(
                index=turn_index,
                observation=turn_observation,
                action=decision.action,
                tool_call=decision.tool_call,
                tool_result=tool_result,
                phase=decision.phase,
                policy_version=policy_version,
            )
            trajectory.turns.append(turn)

            if decision.final_answer is not None:
                final_answer = decision.final_answer
                break
            if decision.tool_call is None and turn_index == self._config.max_turns - 1:
                final_answer = decision.action
                break

        trajectory.final_answer = final_answer

        # Reward is verified in a FRESH sandbox, never the rollout sandbox.
        reward = await asyncio.to_thread(
            self._reward_verifier.verify,
            request=request,
            final_answer=final_answer,
        )

        lag, weight = self._coordinator.staleness_weight(request.policy_version)
        if lag > 0:
            reward = reward.model_copy(
                update={
                    "score": (1.0 if reward.passed else 0.0) * weight,
                    "details": {
                        **reward.details,
                        "staleness_lag": lag,
                        "importance_weight": weight,
                    },
                }
            )

        result = RolloutResult(
            rollout_id=request.rollout_id,
            status=RolloutStatus.SUCCEEDED,
            submitted_policy_version=request.policy_version,
            completed_policy_version=self._coordinator.current_policy,
            staleness=lag,
            reweight_factor=weight,
            importance_weight=weight,
            trajectory=trajectory,
            reward=reward,
        )
        log.info(
            "rollout_completed",
            extra={
                "worker_id": worker_id,
                "rollout_id": request.rollout_id,
                "status": result.status.value,
                "staleness": lag,
                "importance_weight": weight,
                "score": reward.score,
                "passed": reward.passed,
            },
        )
        return result

    def _execute_tool_code(self, request: RolloutRequest, code: str) -> str:
        spec = SandboxSpec(
            image=self._config.sandbox_image,
            command=["python", "-c", code],
            workdir=self._config.sandbox_workdir,
            network_enabled=self._config.sandbox_network_enabled,
            memory_mb=self._config.sandbox_memory_mb,
            cpu_quota=self._config.sandbox_cpu_quota,
            timeout_seconds=self._config.sandbox_timeout_seconds,
            runtime=self._config.sandbox_runtime,
            labels={
                "orchestrator.role": "rollout-tool",
                "orchestrator.rollout_id": request.rollout_id,
                "orchestrator.policy_version": request.policy_version.label,
            },
        )
        result = self._sandbox_manager.run(spec)
        output = result.stdout.strip()
        if result.timed_out:
            return f"[sandbox-timeout] {output}"
        if result.exit_code != 0:
            return f"[sandbox-error exit={result.exit_code}] {output}"
        return output


__all__ = [
    "DeterministicPolicySimulator",
    "PolicyDecision",
    "RemoteOpenAIClient",
    "RolloutPolicy",
    "RolloutWorkerPool",
    "WorkerConfig",
    "build_rollout_policy",
]
