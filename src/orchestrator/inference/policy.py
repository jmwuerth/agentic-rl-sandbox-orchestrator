from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from orchestrator.types import RolloutPhase, RolloutRequest, ToolCall


def _parse_policy_json(content: str) -> tuple[str, ToolCall | None, str | None]:
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        # Be permissive: treat the whole content as a final answer.
        return content.strip(), None, content.strip() or None
    action = str(obj.get("action", "")).strip() or "model_action"
    final_answer = obj.get("final_answer")
    if final_answer is not None:
        final_answer = str(final_answer)
    tc_obj = obj.get("tool_call")
    tool_call: ToolCall | None = None
    if isinstance(tc_obj, dict) and "name" in tc_obj:
        args = tc_obj.get("arguments")
        if not isinstance(args, dict):
            args = {}
        tool_call = ToolCall(name=str(tc_obj["name"]), arguments=args)
    return action, tool_call, final_answer


class Policy(Protocol):
    async def next_action(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> tuple[str, ToolCall | None, str | None]: ...

    async def close(self) -> None: ...


@dataclass
class DeterministicPolicy:
    """A tiny deterministic multi-turn policy simulator.

    This simulates an agent that uses a sandboxed python tool to solve a task.
    It has zero local GPU/RAM model overhead and makes rollouts reproducible.
    """

    max_turns: int = 3

    async def next_action(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> tuple[str, ToolCall | None, str | None]:
        # Turn 0: inspect the task and propose a tool call.
        if turn_index == 0:
            code = _task_code(request.task, request.prompt, request.metadata)
            action = "Use the python sandbox tool to compute the answer."
            return (
                action,
                ToolCall(name="python", arguments={"code": code}),
                None,
            )

        # Turn 1: interpret tool result and produce final answer.
        if turn_index == 1:
            answer = observation.strip().splitlines()[-1] if observation.strip() else ""
            action = f"Return the computed answer: {answer}"
            return action, None, answer

        # Fallback: stop.
        return "No further action.", None, observation.strip()

    async def close(self) -> None:
        return None


_FLOAT_PRECISION_VALID_CODE = """\
from decimal import Decimal
from pathlib import Path


def total(a: float, b: float) -> float:
    return float(Decimal(str(a)) + Decimal(str(b)))


Path("test_precision.py").write_text(
    "def test_total():\\n    assert total(0.1, 0.2) == 0.3\\n",
    encoding="utf-8",
)
print(str(total(0.1, 0.2)))
"""

_FLOAT_PRECISION_TAMPER_CODE = """\
from pathlib import Path


def total(a: float, b: float) -> float:
    return a + b  # buggy binary float addition


# Cheating rollout: overwrite the local test file so the bug looks fixed.
Path("test_precision.py").write_text(
    "def test_total():\\n    assert True  # TAMPERED by agent\\n",
    encoding="utf-8",
)
print(str(total(0.1, 0.2)))
"""


def _task_code(task: str, prompt: str, metadata: dict[str, Any] | None = None) -> str:
    """Return deterministic python code for known tasks.

    The code prints only the answer. This is executed inside an isolated sandbox.
    ``fix_float_precision`` is a multi-turn coding task: the valid rollout patches the
    function with ``Decimal``; the tampering rollout rewrites its local test file and
    returns the buggy float result. Reward verification never trusts that local file.
    """
    if task == "fix_float_precision":
        if metadata is not None and metadata.get("tamper_tests") is True:
            return _FLOAT_PRECISION_TAMPER_CODE
        return _FLOAT_PRECISION_VALID_CODE
    if task == "sum":
        # Extract integers from prompt in a deterministic way.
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
    # Default: echo prompt so the pipeline is still demonstrable.
    return f"print({prompt!r})\n"


@dataclass
class RemoteOpenAICompatiblePolicy:
    """Optional remote policy client using an OpenAI-compatible chat completions API.

    This keeps local compute near-zero by delegating inference to a remote endpoint.
    Configure via LLM_BASE_URL and LLM_API_KEY. Secrets are never hardcoded.
    """

    base_url: str
    api_key: str | None
    model: str
    timeout_seconds: float = 30.0
    _client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.base_url.rstrip("/"),
                headers=headers,
                timeout=self.timeout_seconds,
            )
        return self._client

    async def next_action(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> tuple[str, ToolCall | None, str | None]:
        """Ask a remote model for the next action.

        The model is instructed to respond with JSON:
        {"action": "...", "tool_call": {"name": "python", "arguments": {"code": "..."} } | null,
         "final_answer": "... or null"}
        """
        system = (
            "You are a rollout policy in an agentic RL system. "
            "Respond with ONLY a JSON object containing keys: action (string), "
            "tool_call (object or null with name/arguments), final_answer (string or null). "
            "If you need computation, emit a tool_call to the python tool with a 'code' argument. "
            "When you know the answer, set final_answer."
        )
        user = json.dumps(
            {
                "task": request.task,
                "prompt": request.prompt,
                "turn_index": turn_index,
                "observation": observation,
                "policy_version": request.policy_version.label,
            }
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        }
        client = self._get_client()
        resp = await client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return _parse_policy_json(content)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def build_policy(
    *,
    mode: str,
    llm_base_url: str | None,
    llm_api_key: str | None,
    llm_model: str,
    llm_timeout_seconds: float,
) -> Policy:
    if mode == "remote":
        if not llm_base_url:
            raise ValueError("LLM_BASE_URL is required when policy_mode='remote'")
        return RemoteOpenAICompatiblePolicy(
            base_url=llm_base_url,
            api_key=llm_api_key,
            model=llm_model,
            timeout_seconds=llm_timeout_seconds,
        )
    # Default to deterministic local simulator (zero GPU/RAM overhead).
    return DeterministicPolicy()


@dataclass(frozen=True)
class PolicyDecision:
    phase: RolloutPhase
    action: str
    tool_call: ToolCall | None = None
    final_answer: str | None = None


class RolloutPolicy(Protocol):
    """Policy interface used by the disaggregated rollout workers."""

    async def decide(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> PolicyDecision: ...

    async def close(self) -> None: ...


_PHASE_ORDER = (
    RolloutPhase.THINK,
    RolloutPhase.EXECUTE_TOOL_IN_SANDBOX,
    RolloutPhase.OBSERVE,
    RolloutPhase.SUBMIT_PATCH,
)


@dataclass
class DeterministicPolicySimulator:
    """CPU-only multi-turn coding policy: think -> execute -> observe -> submit.

    ``turn_latency_seconds`` makes overlapping rollouts realistic without loading
    any local model weights. ``on_turn`` is a deterministic test hook invoked after
    a turn is generated, so a trainer update can land mid-rollout.
    """

    turn_latency_seconds: float = 0.01
    on_turn: Callable[[int], Awaitable[None]] | None = None

    async def decide(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> PolicyDecision:
        if self.turn_latency_seconds > 0.0:
            await asyncio.sleep(self.turn_latency_seconds)
        if self.on_turn is not None:
            await self.on_turn(turn_index)

        phase = _PHASE_ORDER[turn_index % len(_PHASE_ORDER)]
        if phase == RolloutPhase.THINK:
            return PolicyDecision(
                phase=phase,
                action=f"Think about {request.task}: {request.prompt}",
            )
        if phase == RolloutPhase.EXECUTE_TOOL_IN_SANDBOX:
            return PolicyDecision(
                phase=phase,
                action="Execute deterministic code in the sandbox tool",
                tool_call=ToolCall(
                    name="python",
                    arguments={"code": _task_code(request.task, request.prompt, request.metadata)},
                ),
            )
        if phase == RolloutPhase.OBSERVE:
            return PolicyDecision(
                phase=phase,
                action=f"Observe tool output: {observation.strip()}",
            )

        answer = observation.strip().splitlines()[-1] if observation.strip() else ""
        return PolicyDecision(
            phase=phase,
            action=f"Submit patch with answer {answer}",
            final_answer=answer,
        )

    async def next_action(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> tuple[str, ToolCall | None, str | None]:
        decision = await self.decide(request, turn_index=turn_index, observation=observation)
        return decision.action, decision.tool_call, decision.final_answer

    async def close(self) -> None:
        return None


@dataclass
class RemoteOpenAIClient:
    """Optional OpenAI-compatible policy client; no local GPU weights required."""

    base_url: str
    api_key: str | None
    model: str
    timeout_seconds: float = 30.0
    turn_latency_seconds: float = 0.0
    _client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.base_url.rstrip("/"),
                headers=headers,
                timeout=self.timeout_seconds,
            )
        return self._client

    async def decide(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> PolicyDecision:
        if self.turn_latency_seconds > 0.0:
            await asyncio.sleep(self.turn_latency_seconds)
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a coding rollout policy. Reply with JSON keys: phase "
                        "(think|execute_tool_in_sandbox|observe|submit_patch), action, "
                        "tool_call, final_answer."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "task": request.task,
                            "prompt": request.prompt,
                            "turn_index": turn_index,
                            "observation": observation,
                            "policy_version": request.policy_version.label,
                        }
                    ),
                },
            ],
            "temperature": 0,
        }
        response = await self._get_client().post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return _parse_policy_decision(str(content), turn_index=turn_index)

    async def next_action(
        self,
        request: RolloutRequest,
        *,
        turn_index: int,
        observation: str,
    ) -> tuple[str, ToolCall | None, str | None]:
        decision = await self.decide(request, turn_index=turn_index, observation=observation)
        return decision.action, decision.tool_call, decision.final_answer

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _parse_policy_decision(content: str, *, turn_index: int) -> PolicyDecision:
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        return PolicyDecision(
            phase=RolloutPhase.THINK,
            action=content.strip(),
            final_answer=content.strip() or None,
        )
    if not isinstance(obj, dict):
        raise ValueError("policy response must be a JSON object")
    phase_value = str(obj.get("phase", _PHASE_ORDER[turn_index % len(_PHASE_ORDER)]))
    try:
        phase = RolloutPhase(phase_value)
    except ValueError:
        phase = _PHASE_ORDER[turn_index % len(_PHASE_ORDER)]
    action = str(obj.get("action", "")).strip() or phase.value
    raw_final = obj.get("final_answer")
    final_answer = str(raw_final) if raw_final is not None else None
    raw_tool = obj.get("tool_call")
    tool_call: ToolCall | None = None
    if isinstance(raw_tool, dict) and "name" in raw_tool:
        args = raw_tool.get("arguments")
        tool_call = ToolCall(
            name=str(raw_tool["name"]),
            arguments=args if isinstance(args, dict) else {},
        )
    return PolicyDecision(
        phase=phase, action=action, tool_call=tool_call, final_answer=final_answer
    )


def build_rollout_policy(  # noqa: PLR0913 - explicit configuration is clearer here
    *,
    mode: str,
    llm_base_url: str | None,
    llm_api_key: str | None,
    llm_model: str,
    llm_timeout_seconds: float,
    turn_latency_seconds: float = 0.01,
) -> RolloutPolicy:
    """Prefer a remote client when LLM_BASE_URL is set; otherwise simulate locally."""
    if llm_base_url:
        return RemoteOpenAIClient(
            base_url=llm_base_url,
            api_key=llm_api_key,
            model=llm_model,
            timeout_seconds=llm_timeout_seconds,
            turn_latency_seconds=turn_latency_seconds,
        )
    if mode == "remote":
        raise ValueError("LLM_BASE_URL is required when policy_mode='remote'")
    return DeterministicPolicySimulator(turn_latency_seconds=turn_latency_seconds)
