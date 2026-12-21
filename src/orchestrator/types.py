from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class PolicyVersion(BaseModel):
    """Monotonic policy identifier (pi_0, pi_1, ...)."""

    epoch: int = Field(ge=0)

    def __str__(self) -> str:
        return f"pi_{self.epoch}"

    @property
    def label(self) -> str:
        return str(self)

    def staleness(self, current: PolicyVersion) -> int:
        return max(0, current.epoch - self.epoch)


class RolloutStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RolloutPhase(StrEnum):
    THINK = "think"
    EXECUTE_TOOL_IN_SANDBOX = "execute_tool_in_sandbox"
    OBSERVE = "observe"
    SUBMIT_PATCH = "submit_patch"


class RolloutRequest(BaseModel):
    rollout_id: str
    prompt: str
    task: str = Field(description="Deterministic task name understood by the simulator/verifier.")
    policy_version: PolicyVersion
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Turn(BaseModel):
    index: int = Field(ge=0)
    observation: str
    action: str
    tool_call: ToolCall | None = None
    tool_result: str | None = None
    phase: RolloutPhase = RolloutPhase.THINK
    policy_version: PolicyVersion = Field(default_factory=lambda: PolicyVersion(epoch=0))


class Trajectory(BaseModel):
    rollout_id: str
    policy_version: PolicyVersion
    turns: list[Turn] = Field(default_factory=list)
    final_answer: str | None = None


class RewardResult(BaseModel):
    rollout_id: str
    score: float
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    verified_in_fresh_sandbox: bool = True


class RolloutResult(BaseModel):
    rollout_id: str
    status: RolloutStatus
    submitted_policy_version: PolicyVersion
    completed_policy_version: PolicyVersion
    staleness: int = Field(ge=0)
    reweight_factor: float = Field(gt=0.0, le=1.0)
    importance_weight: float = Field(default=1.0, gt=0.0, le=1.0)
    trajectory: Trajectory | None = None
    reward: RewardResult | None = None
    error: str | None = None


class QueueDecision(StrEnum):
    ENQUEUED = "enqueued"
    DROPPED_STALE = "dropped_stale"
    REWEIGHTED = "reweighted"


class QueueEvent(BaseModel):
    rollout_id: str
    policy_version: PolicyVersion
    decision: QueueDecision
    staleness: int = 0
    reweight_factor: float = 1.0
    reason: str | None = None


class SubmitRolloutResponse(BaseModel):
    rollout_id: str
    accepted: bool
    decision: QueueDecision
    policy_version: PolicyVersion
    staleness: int = 0
    reweight_factor: float = 1.0
    message: str | None = None


class PolicyUpdateRequest(BaseModel):
    # Either set an explicit epoch or bump by 1.
    epoch: int | None = Field(default=None, ge=0)


class PolicyUpdateResponse(BaseModel):
    previous: PolicyVersion
    current: PolicyVersion


class MetricsSnapshot(BaseModel):
    current_policy_version: PolicyVersion
    queue_depth: int
    queue_maxsize: int
    submitted: int
    enqueued: int
    dropped_stale: int
    reweighted: int
    completed: int
    failed: int
    avg_staleness: float
    active_workers: int
    dropped_stale_count: int = 0
    backpressure_count: int = 0
    avg_staleness_lag: float = 0.0
    completed_queue_depth: int = 0
    completed_queue_maxsize: int = 0


class HealthResponse(BaseModel):
    status: Literal["ok"]
    current_policy_version: PolicyVersion
