from __future__ import annotations

from orchestrator.reward.verifier import RewardVerifier
from orchestrator.sandbox.manager import SandboxResult, SandboxSpec
from orchestrator.types import PolicyVersion, RolloutRequest


class FakeSandboxManager:
    def __init__(self) -> None:
        self.specs: list[SandboxSpec] = []

    def run(self, spec: SandboxSpec) -> SandboxResult:
        self.specs.append(spec)
        # Simulate the verifier's reference computation result.
        # The command is ["python", "-c", <code>]; run the code mentally: sum 2+3 = 5.
        return SandboxResult(
            exit_code=0,
            stdout="5\n",
            stderr="",
            timed_out=False,
            duration_ms=10,
            container_id="fake-container",
        )


def test_reward_verifier_uses_fresh_sandbox() -> None:
    mgr = FakeSandboxManager()
    verifier = RewardVerifier(sandbox_manager=mgr, image="python:3.12-slim")  # type: ignore[arg-type]
    req = RolloutRequest(
        rollout_id="r1",
        prompt="add 2 and 3",
        task="sum",
        policy_version=PolicyVersion(epoch=0),
    )

    result = verifier.verify(request=req, final_answer="5")

    assert result.passed is True
    assert result.score == 1.0
    assert result.verified_in_fresh_sandbox is True
    assert result.details["expected"] == "5"
    # Ensure we actually executed in a sandbox (fresh container path).
    assert len(mgr.specs) == 1
    spec = mgr.specs[0]
    assert spec.labels is not None
    assert spec.labels["orchestrator.role"] == "reward-verifier"


def test_reward_verifier_fails_on_wrong_answer() -> None:
    mgr = FakeSandboxManager()
    verifier = RewardVerifier(sandbox_manager=mgr)  # type: ignore[arg-type]
    req = RolloutRequest(
        rollout_id="r2",
        prompt="add 2 and 3",
        task="sum",
        policy_version=PolicyVersion(epoch=0),
    )

    result = verifier.verify(request=req, final_answer="999")

    assert result.passed is False
    assert result.score == 0.0
    assert result.details["actual"] == "999"
