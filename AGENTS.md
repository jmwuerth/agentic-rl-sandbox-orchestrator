# AGENTS.md

This repository is a small, production-shaped reference for **asynchronous agentic RL infrastructure**.
It demonstrates how to disaggregate rollout generation, isolate untrusted tool execution in sandboxes,
and keep training signals usable under policy-version skew.

## What this repo demonstrates

- **Disaggregated rollout workers**: rollout generation runs in an async worker pool, separate from the
  control plane API. The policy can be a local deterministic simulator (zero GPU/RAM overhead) or a
  remote OpenAI-compatible endpoint.
- **Bounded queue + backpressure**: rollouts enter a bounded `asyncio.Queue`. When full, submissions
  get an explicit backpressure response (HTTP 429) instead of unbounded memory growth.
- **Policy-version staleness tracking**: every rollout is tagged with the policy version it was sampled
  from (`pi_0`, `pi_1`, ...). On enqueue and on completion we compute staleness against the current
  policy. Too-stale rollouts are dropped; mildly stale rollouts are accepted but **reweighted**.
- **Isolated untrusted tool execution**: tool calls execute in ephemeral Docker containers created via
  the Python Docker SDK (`docker.from_env()`). Containers are network-disabled by default, resource
  limited, and removed after use.
- **Fresh-sandbox reward verification**: reward grading runs in a **clean, fresh container**. This is
  intentional: the rollout container may have been modified by the agent (files, packages, side effects),
  so verifying there would permit reward hacking or accidental contamination.

## Layout (vertical slice)

```
src/orchestrator/
  api/            # FastAPI control plane (/rollouts/submit, /policy/update, /metrics, /health)
  rollout_queue/  # Bounded queues, backpressure, policy store, staleness eviction/reweighting coordinator
  sandbox/        # Ephemeral Docker sandbox manager (docker.from_env)
  inference/      # Disaggregated rollout workers + CPU-only simulator / optional remote client
  reward/         # Fresh-sandbox reward verifier
  config.py       # Env-based settings (no hardcoded secrets)
  logging.py      # Structured JSON logging
  types.py        # Shared typed models
```

## Key design decisions

1. **No hardcoded secrets**. Configuration comes from environment variables. `LLM_API_KEY` is optional
   and only used when `POLICY_MODE=remote`.
2. **Docker Desktop on macOS (arm64) friendly**. Defaults use the multi-arch `python:3.12-slim` image
   and no special runtime. `src/orchestrator/sandbox/Dockerfile.sandbox` builds a native-arm64,
   non-root image with network utilities removed. Sandboxes always use `network_mode=none`, a
   read-only root filesystem plus a 16 MB `/tmp` tmpfs, `128m` memory, half a CPU, 64 PIDs,
   `cap_drop=["ALL"]`, and a hard 3-second tool-call timeout. For Linux production hosts with
   gVisor installed, set `SANDBOX_RUNTIME=runsc`.
3. **Strict typing**. The codebase targets `mypy --strict`.
4. **Deterministic by default**. The default policy is a local simulator so the demo runs with zero model
   dependencies and no local GPU.
5. **Explicit staleness policy**. `MAX_STALENESS` controls drop/reweight behavior; metrics expose drops,
   reweights, and average staleness so operators can see skew.

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the API (requires Docker running for sandbox execution)
uvicorn orchestrator.api.app:app --reload
```

### Example flow

```bash
# Submit a rollout (uses current policy version)
curl -s -X POST localhost:8000/rollouts/submit \
  -H 'content-type: application/json' \
  -d '{"rollout_id":"r1","task":"sum","prompt":"add 2 and 3"}'

# Advance policy version (makes older rollouts stale)
curl -s -X POST localhost:8000/policy/update -H 'content-type: application/json' -d '{}'

# Inspect metrics
curl -s localhost:8000/metrics
```

## Configuration (env)

- `ROLLOUT_QUEUE_MAXSIZE` (default 128) - bounded pending-queue size; triggers backpressure when full.
- `COMPLETED_QUEUE_MAXSIZE` (default 128) - bounded trainer-facing completed-rollout queue.
- `MAX_STALENESS` (default 2) - max policy-version lag before a pending rollout is dropped.
- `MAX_STALENESS_LAG` (default 2) - trainer-side eviction lag; older completed rollouts are dropped.
- `TURN_LATENCY_SECONDS` (default 0.01) - per-turn simulator delay for realistic rollout overlap.
- `STALE_REWEIGHT_FACTOR` (default 0.2) - floor for stale rollout importance-sampling weights.
- `ROLLOUT_WORKERS` (default 2) - number of async rollout workers.
- `POLICY_MODE` (`deterministic` | `remote`, default `deterministic`).
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` - used only for remote mode.
- `SANDBOX_IMAGE` (default `python:3.12-slim`).
- `SANDBOX_RUNTIME` (optional, e.g. `runsc` for gVisor on Linux).
- `SANDBOX_TIMEOUT_SECONDS` (default 3; hard-capped at 3), `SANDBOX_MEMORY_MB` (default 128),
  `SANDBOX_CPU_QUOTA`, `SANDBOX_WORKDIR` (default `/tmp`), `SANDBOX_NETWORK_ENABLED` (must remain
  false; sandboxes are always network-isolated).

## Tests & checks

```bash
ruff check .
mypy --strict src
pytest
```

## Notes for agents

- Prefer small, typed, testable modules. Keep the vertical-slice boundaries intact.
- Do not add hardcoded credentials or host-specific secrets.
- Sandbox execution is the trust boundary: treat tool code as untrusted.
- Reward verification must remain independent from the rollout execution container.
- When changing staleness semantics, update both queue logic and metrics/tests together.
