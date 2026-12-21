from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables.

    No secrets are hardcoded. Sensitive values (e.g. LLM_API_KEY) are read from env.
    """

    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False, extra="ignore")

    # Control plane
    app_name: str = "agentic-rl-sandbox-orchestrator"
    log_level: str = "INFO"

    # Queue / rollout policy
    rollout_queue_maxsize: int = Field(default=128, ge=1)
    completed_queue_maxsize: int = Field(default=128, ge=1)
    max_staleness: int = Field(default=2, ge=0, description="Max policy version lag allowed.")
    max_staleness_lag: int = Field(
        default=2, ge=0, description="Trainer-side staleness eviction lag."
    )
    stale_reweight_factor: float = Field(default=0.2, gt=0.0, le=1.0)
    turn_latency_seconds: float = Field(default=0.01, ge=0.0)

    # Workers
    rollout_workers: int = Field(default=2, ge=1)
    worker_poll_seconds: float = Field(default=0.1, gt=0.0)

    # Sandbox (Docker Desktop on macOS arm64 by default)
    sandbox_image: str = "python:3.12-slim"
    sandbox_runtime: str | None = Field(
        default=None,
        description="Optional container runtime (e.g. 'runsc' for gVisor on Linux).",
    )
    sandbox_timeout_seconds: int = Field(default=3, ge=1)
    sandbox_memory_mb: int = Field(default=128, ge=64)
    sandbox_cpu_quota: int = Field(default=50_000, ge=1000)
    sandbox_network_enabled: bool = False
    sandbox_workdir: str = "/tmp"

    # Inference / policy simulation
    policy_mode: str = Field(
        default="deterministic",
        description="'deterministic' (local, zero GPU) or 'remote' (OpenAI-compatible HTTP).",
    )
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)


def get_settings() -> Settings:
    return Settings()
