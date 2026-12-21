from __future__ import annotations

import re
import time

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.config import Settings
from orchestrator.sandbox.manager import SandboxResult, SandboxSpec
from orchestrator.types import RolloutStatus


class FakeSandboxManager:
    """Fake sandbox that evaluates the known deterministic tasks locally.

    This keeps API tests fast and avoids requiring a Docker daemon while still
    exercising the full control-plane + queue + worker + verifier wiring.
    """

    def run(self, spec: SandboxSpec) -> SandboxResult:
        cmd = spec.command
        code = cmd[2] if isinstance(cmd, list) and len(cmd) >= 3 else ""
        output = _eval_code(code)
        return SandboxResult(
            exit_code=0,
            stdout=f"{output}\n",
            stderr="",
            timed_out=False,
            duration_ms=1,
            container_id="fake",
        )


def _literal_text(code: str) -> str:
    match = re.search(r"text = ('.*?'|\".*?\")", code, re.DOTALL)
    return match.group(1)[1:-1] if match else ""


def _eval_code(code: str) -> str:
    # Extremely small evaluator for the known test tasks.
    if "sum(nums)" in code:
        text = _literal_text(code)
        return str(sum(int(value) for value in re.findall(r"-?\d+", text)))
    if "print(text[::-1])" in code:
        return _literal_text(code)[::-1]
    if "print(text.upper())" in code:
        return _literal_text(code).upper()
    if code.startswith("print("):
        inner = code[len("print(") : -2]
        if inner.startswith(("'", '"')) and inner.endswith(inner[0]):
            return inner[1:-1]
    return ""


@pytest.fixture()
def app_client() -> TestClient:
    settings = Settings(
        rollout_workers=1,
        rollout_queue_maxsize=8,
        max_staleness=1,
        worker_poll_seconds=0.01,
        policy_mode="deterministic",
        sandbox_image="python:3.12-slim",
    )
    app = create_app(settings)
    # Patch in fake sandbox manager before startup so workers/verifier use it.
    fake = FakeSandboxManager()
    state = app.state.state
    state.sandbox_manager = fake
    state.reward_verifier.sandbox_manager = fake  # type: ignore[attr-defined]
    state.worker_pool._sandbox_manager = fake  # type: ignore[attr-defined]
    state.worker_pool._reward_verifier.sandbox_manager = fake  # type: ignore[attr-defined]
    return TestClient(app)


def _wait_for_result(
    client: TestClient, rollout_id: str, timeout_s: float = 2.0
) -> dict[str, object] | None:
    deadline = time.time() + timeout_s
    last: dict[str, object] | None = None
    while time.time() < deadline:
        resp = client.get(f"/rollouts/{rollout_id}")
        if resp.status_code == 200:
            last = resp.json()
            if last["status"] in {"succeeded", "failed", "cancelled"}:
                return last
        time.sleep(0.02)
    return last


def test_health_and_metrics(app_client: TestClient) -> None:
    with app_client:
        health = app_client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        metrics = app_client.get("/metrics")
        assert metrics.status_code == 200
        body = metrics.json()
        assert body["queue_maxsize"] == 8
        assert body["current_policy_version"]["epoch"] == 0


def test_submit_and_complete_rollout(app_client: TestClient) -> None:
    with app_client:
        resp = app_client.post(
            "/rollouts/submit",
            json={"rollout_id": "r1", "task": "sum", "prompt": "add 2 and 3"},
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["accepted"] is True
        assert body["decision"] == "enqueued"

        result = _wait_for_result(app_client, "r1")
        assert result is not None
        assert result["status"] == RolloutStatus.SUCCEEDED.value
        assert result["reward"]["passed"] is True
        assert result["reward"]["verified_in_fresh_sandbox"] is True
        assert result["trajectory"]["final_answer"] == "5"


def test_policy_update_and_stale_drop(app_client: TestClient) -> None:
    with app_client:
        # Advance policy twice so epoch 0 becomes too stale (max_staleness=1).
        r1 = app_client.post("/policy/update", json={})
        assert r1.status_code == 200
        r2 = app_client.post("/policy/update", json={})
        assert r2.status_code == 200
        assert r2.json()["current"]["epoch"] == 2

        resp = app_client.post(
            "/rollouts/submit",
            json={
                "rollout_id": "stale-1",
                "task": "sum",
                "prompt": "add 2 and 3",
                "policy_version": 0,
            },
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["accepted"] is False
        assert body["decision"] == "dropped_stale"
        assert body["staleness"] == 2

        metrics = app_client.get("/metrics").json()
        assert metrics["dropped_stale"] >= 1
