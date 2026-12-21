from __future__ import annotations

import pytest

from orchestrator.inference.policy import DeterministicPolicy
from orchestrator.types import PolicyVersion, RolloutRequest


@pytest.mark.asyncio
async def test_deterministic_policy_multi_turn_sum() -> None:
    policy = DeterministicPolicy()
    req = RolloutRequest(
        rollout_id="r1",
        prompt="add 2 and 3",
        task="sum",
        policy_version=PolicyVersion(epoch=0),
    )

    _action0, tool_call, final0 = await policy.next_action(
        req, turn_index=0, observation=req.prompt
    )
    assert tool_call is not None
    assert tool_call.name == "python"
    assert "sum(nums)" in str(tool_call.arguments["code"])
    assert final0 is None

    action1, tool_call1, final1 = await policy.next_action(req, turn_index=1, observation="5")
    assert tool_call1 is None
    assert final1 == "5"
    assert "5" in action1
