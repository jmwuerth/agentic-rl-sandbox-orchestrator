from __future__ import annotations

from dataclasses import dataclass

from orchestrator.logging import get_logger
from orchestrator.sandbox.manager import SandboxManager, SandboxSpec
from orchestrator.types import RewardResult, RolloutRequest

log = get_logger(__name__)


@dataclass
class RewardVerifier:
    """Verifies rollout answers in a fresh, untampered sandbox.

    Why a fresh sandbox?
    - The rollout sandbox may have been modified by the agent's tool calls (written files,
      installed packages, changed state). Using it for grading would allow reward hacking
      or accidental contamination.
    - A fresh container provides a clean, reproducible environment for deterministic checks.

    This verifier computes the expected answer independently in a new sandbox and compares
    it to the rollout's final answer.
    """

    sandbox_manager: SandboxManager
    image: str = "python:3.12-slim"
    runtime: str | None = None
    timeout_seconds: int = 3
    memory_mb: int = 128
    cpu_quota: int = 50_000
    network_enabled: bool = False
    workdir: str = "/tmp"

    def verify(self, *, request: RolloutRequest, final_answer: str | None) -> RewardResult:
        expected = self._expected_answer(request)
        actual = (final_answer or "").strip()

        passed = actual == expected.strip()
        score = 1.0 if passed else 0.0

        log.info(
            "reward_verified",
            extra={
                "rollout_id": request.rollout_id,
                "task": request.task,
                "passed": passed,
                "score": score,
                "fresh_sandbox": True,
            },
        )
        return RewardResult(
            rollout_id=request.rollout_id,
            score=score,
            passed=passed,
            details={
                "task": request.task,
                "expected": expected.strip(),
                "actual": actual,
                "verification": "fresh_sandbox",
            },
            verified_in_fresh_sandbox=True,
        )

    def _expected_answer(self, request: RolloutRequest) -> str:
        """Compute the expected answer in a fresh sandbox.

        The computation is intentionally independent from the rollout's tool container.
        """
        code = _verification_code(request.task, request.prompt)
        spec = SandboxSpec(
            image=self.image,
            command=["python", "-c", code],
            workdir=self.workdir,
            network_enabled=self.network_enabled,
            memory_mb=self.memory_mb,
            cpu_quota=self.cpu_quota,
            timeout_seconds=self.timeout_seconds,
            runtime=self.runtime,
            labels={
                "orchestrator.role": "reward-verifier",
                "orchestrator.rollout_id": request.rollout_id,
                "orchestrator.policy_version": request.policy_version.label,
            },
        )
        result = self.sandbox_manager.run(spec)
        if result.timed_out:
            return "[verification-timeout]"
        if result.exit_code != 0:
            return f"[verification-error exit={result.exit_code}] {result.stdout.strip()}"
        # Take the last non-empty line as the answer.
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        return lines[-1] if lines else ""


_FLOAT_PRECISION_EXPECTED_CODE = """\
from decimal import Decimal

print(str(float(Decimal("0.1") + Decimal("0.2"))))
"""


def _verification_code(task: str, prompt: str) -> str:
    """Deterministic reference computation for supported tasks.

    ``fix_float_precision`` is intentionally independent of any file the rollout
    container may have written: the reference answer is recomputed from stdlib
    ``Decimal`` in a brand-new sandbox, so tampering with a local test cannot pass.
    """
    if task == "fix_float_precision":
        return _FLOAT_PRECISION_EXPECTED_CODE
    if task == "sum":
        return (
            "import re\n"
            f"text = {prompt!r}\n"
            "nums = [int(x) for x in re.findall(r'-?\\d+', text)]\n"
            "print(sum(nums))\n"
        )
    if task == "reverse_string":
        return f"text = {prompt!r}\nprint(text[::-1])\n"
    if task == "uppercase":
        return f"text = {prompt!r}\nprint(text.upper())\n"
    # Default: echo prompt.
    return f"print({prompt!r})\n"
