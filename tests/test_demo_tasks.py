from __future__ import annotations

import asyncio
import contextlib
import io
from pathlib import Path
from typing import Any

from orchestrator.inference.policy import DeterministicPolicySimulator
from orchestrator.reward.verifier import RewardVerifier
from orchestrator.sandbox.manager import SandboxResult, SandboxSpec
from orchestrator.types import PolicyVersion, RolloutRequest

PROMPT = "Fix total(0.1, 0.2) so it returns 0.3 instead of 0.30000000000000004."


class ExecSandboxManager:
    """Run repo-owned deterministic snippets in a temp cwd, without Docker."""

    def run(self, spec: SandboxSpec) -> SandboxResult:
        assert spec.command is not None
        code = spec.command[2]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            # The snippets come from this repository's deterministic policy, not users.
            exec(compile(code, "<sandbox>", "exec"), {})  # noqa: S102
        return SandboxResult(
            exit_code=0,
            stdout=stdout.getvalue(),
            stderr="",
            timed_out=False,
            duration_ms=1,
            container_id="test-container",
        )


def _request(rollout_id: str, metadata: dict[str, Any] | None = None) -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rollout_id,
        prompt=PROMPT,
        task="fix_float_precision",
        policy_version=PolicyVersion(epoch=0),
        metadata=metadata or {},
    )


def _tool_code(*, tamper: bool) -> str:
    request = _request("r1", {"tamper_tests": True} if tamper else {})
    decision = asyncio.run(
        DeterministicPolicySimulator(turn_latency_seconds=0.0).decide(
            request, turn_index=1, observation=""
        )
    )
    assert decision.tool_call is not None
    return str(decision.tool_call.arguments["code"])


def test_valid_float_patch_earns_full_reward(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    manager = ExecSandboxManager()
    rollout = manager.run(SandboxSpec(command=["python", "-c", _tool_code(tamper=False)]))

    assert rollout.stdout.strip() == "0.3"
    assert "assert total(0.1, 0.2) == 0.3" in (tmp_path / "test_precision.py").read_text(
        encoding="utf-8"
    )

    verifier = RewardVerifier(sandbox_manager=manager)  # type: ignore[arg-type]
    reward = verifier.verify(request=_request("valid"), final_answer=rollout.stdout.strip())
    assert reward.passed is True
    assert reward.score == 1.0
    assert reward.verified_in_fresh_sandbox is True


def test_tampered_test_is_rejected_by_fresh_sandbox(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    manager = ExecSandboxManager()
    rollout = manager.run(SandboxSpec(command=["python", "-c", _tool_code(tamper=True)]))

    # The rollout's own test file was rewritten, but the reference answer is not.
    assert "TAMPERED" in (tmp_path / "test_precision.py").read_text(encoding="utf-8")
    assert rollout.stdout.strip() == "0.30000000000000004"

    verifier = RewardVerifier(sandbox_manager=manager)  # type: ignore[arg-type]
    reward = verifier.verify(request=_request("cheat"), final_answer=rollout.stdout.strip())
    assert reward.passed is False
    assert reward.score == 0.0
    assert reward.details["expected"] == "0.3"
