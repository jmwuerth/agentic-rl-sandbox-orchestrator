from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from orchestrator.config import Settings, get_settings
from orchestrator.inference.policy import build_rollout_policy
from orchestrator.inference.worker import RolloutWorkerPool, WorkerConfig
from orchestrator.logging import configure_logging, get_logger
from orchestrator.reward.verifier import RewardVerifier
from orchestrator.rollout_queue.coordinator import PolicyVersionStore, RolloutCoordinator
from orchestrator.rollout_queue.queue import RolloutQueue
from orchestrator.sandbox.manager import SandboxManager
from orchestrator.types import (
    HealthResponse,
    MetricsSnapshot,
    PolicyUpdateRequest,
    PolicyUpdateResponse,
    PolicyVersion,
    QueueDecision,
    RolloutRequest,
    RolloutResult,
    SubmitRolloutResponse,
)

log = get_logger(__name__)


class SubmitRolloutBody(BaseModel):
    rollout_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    task: str = Field(default="sum", min_length=1)
    policy_version: int | None = Field(
        default=None,
        ge=0,
        description="Policy epoch the rollout was sampled from. Defaults to current.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.policy_store = PolicyVersionStore()
        self.queue = RolloutQueue(
            maxsize=settings.rollout_queue_maxsize,
            max_staleness=settings.max_staleness,
            stale_reweight_factor=settings.stale_reweight_factor,
            policy_store=self.policy_store,
        )
        self.coordinator = RolloutCoordinator(
            policy_store=self.policy_store,
            maxsize=settings.completed_queue_maxsize,
            max_staleness_lag=settings.max_staleness_lag,
            stale_reweight_factor=settings.stale_reweight_factor,
        )
        self.sandbox_manager = SandboxManager()
        self.reward_verifier = RewardVerifier(
            sandbox_manager=self.sandbox_manager,
            image=settings.sandbox_image,
            runtime=settings.sandbox_runtime,
            timeout_seconds=settings.sandbox_timeout_seconds,
            memory_mb=settings.sandbox_memory_mb,
            cpu_quota=settings.sandbox_cpu_quota,
            network_enabled=settings.sandbox_network_enabled,
            workdir=settings.sandbox_workdir,
        )
        self.policy = build_rollout_policy(
            mode=settings.policy_mode,
            llm_base_url=settings.llm_base_url,
            llm_api_key=settings.llm_api_key,
            llm_model=settings.llm_model,
            llm_timeout_seconds=settings.llm_timeout_seconds,
            turn_latency_seconds=settings.turn_latency_seconds,
        )
        self.worker_pool = RolloutWorkerPool(
            queue=self.queue,
            coordinator=self.coordinator,
            policy=self.policy,
            sandbox_manager=self.sandbox_manager,
            reward_verifier=self.reward_verifier,
            config=WorkerConfig(
                poll_seconds=settings.worker_poll_seconds,
                turn_latency_seconds=settings.turn_latency_seconds,
                sandbox_image=settings.sandbox_image,
                sandbox_runtime=settings.sandbox_runtime,
                sandbox_timeout_seconds=settings.sandbox_timeout_seconds,
                sandbox_memory_mb=settings.sandbox_memory_mb,
                sandbox_cpu_quota=settings.sandbox_cpu_quota,
                sandbox_network_enabled=settings.sandbox_network_enabled,
                sandbox_workdir=settings.sandbox_workdir,
            ),
            num_workers=settings.rollout_workers,
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state: AppState = app.state.state
        await state.worker_pool.start()
        log.info(
            "app_started",
            extra={
                "policy_mode": state.settings.policy_mode,
                "queue_maxsize": state.settings.rollout_queue_maxsize,
                "max_staleness": state.settings.max_staleness,
            },
        )
        try:
            yield
        finally:
            await state.worker_pool.stop()
            await state.policy.close()
            log.info("app_stopped")

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.state.state = AppState(settings)

    def _state() -> AppState:
        return app.state.state  # type: ignore[no-any-return]

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", current_policy_version=_state().queue.current_policy)

    @app.get("/metrics", response_model=MetricsSnapshot)
    async def metrics() -> MetricsSnapshot:
        state = _state()
        snapshot = state.queue.snapshot(active_workers=state.worker_pool.active_workers)
        coordinator_metrics = state.coordinator.snapshot()
        return snapshot.model_copy(
            update={
                "dropped_stale_count": coordinator_metrics.dropped_stale_count,
                "backpressure_count": coordinator_metrics.backpressure_count,
                "avg_staleness_lag": coordinator_metrics.avg_staleness_lag,
                "completed_queue_depth": coordinator_metrics.queue_depth,
                "completed_queue_maxsize": coordinator_metrics.queue_maxsize,
            }
        )

    @app.post("/policy/update", response_model=PolicyUpdateResponse)
    async def policy_update(body: PolicyUpdateRequest) -> PolicyUpdateResponse:
        state = _state()
        if body.epoch is None:
            previous, current = await state.coordinator.bump_policy_version()
        else:
            previous, current = await state.coordinator.set_policy_version(
                PolicyVersion(epoch=body.epoch)
            )
        return PolicyUpdateResponse(previous=previous, current=current)

    @app.post("/rollouts/submit", response_model=SubmitRolloutResponse, status_code=202)
    async def submit_rollout(body: SubmitRolloutBody) -> SubmitRolloutResponse:
        state = _state()
        policy_version = (
            PolicyVersion(epoch=body.policy_version)
            if body.policy_version is not None
            else state.queue.current_policy
        )
        request = RolloutRequest(
            rollout_id=body.rollout_id,
            prompt=body.prompt,
            task=body.task,
            policy_version=policy_version,
            metadata=body.metadata,
        )
        try:
            event = await state.queue.try_put(request)
        except asyncio.QueueFull as exc:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "queue_full",
                    "message": "Rollout queue is at capacity; backpressure applied.",
                    "queue_maxsize": state.queue.maxsize,
                },
            ) from exc

        return SubmitRolloutResponse(
            rollout_id=body.rollout_id,
            accepted=event.decision != QueueDecision.DROPPED_STALE,
            decision=event.decision,
            policy_version=policy_version,
            staleness=event.staleness,
            reweight_factor=event.reweight_factor,
            message=event.reason,
        )

    @app.get("/rollouts/{rollout_id}", response_model=RolloutResult)
    async def get_rollout(rollout_id: str) -> RolloutResult:
        state = _state()
        result = await state.worker_pool.get_result(rollout_id)
        if result is None:
            raise HTTPException(
                status_code=404, detail={"error": "not_found", "rollout_id": rollout_id}
            )
        return result

    @app.get("/rollouts", response_model=list[RolloutResult])
    async def list_rollouts() -> list[RolloutResult]:
        state = _state()
        results = await state.worker_pool.results()
        return list(results.values())

    return app


app = create_app()
