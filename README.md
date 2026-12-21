# agentic-rl-sandbox-orchestrator

A production-shaped **reference implementation of asynchronous agentic RL infrastructure**. It separates the
control plane from rollout generation, treats untrusted tool execution as a hard trust boundary, and keeps
training signals usable when the policy changes while trajectories are still in flight.

The default policy is a deterministic, CPU-only multi-turn simulator (`pi_0`, no GPU/RAM model weights). An
optional OpenAI-compatible client can be enabled with environment variables. Nothing is hardcoded, including
credentials.

## Contents

- [Why this shape](#why-this-shape)
- [Architecture](#architecture)
- [Synchronous colocated vs. asynchronous disaggregated RL](#synchronous-colocated-vs-asynchronous-disaggregated-rl)
- [Quick start](#quick-start)
- [End-to-end demo](#end-to-end-demo)
- [Rollout lifecycle and policy-version skew](#rollout-lifecycle-and-policy-version-skew)
- [Sandbox trust boundary](#sandbox-trust-boundary)
- [Fresh-sandbox reward verification](#fresh-sandbox-reward-verification)
- [API reference](#api-reference)
- [Metrics reference](#metrics-reference)
- [Configuration reference](#configuration-reference)
- [Quality gates](#quality-gates)
- [How this pairs with sibling repositories](#how-this-pairs-with-sibling-repositories)
- [Repository layout](#repository-layout)
- [Troubleshooting (Docker Desktop on macOS)](#troubleshooting-docker-desktop-on-macos)

---

## Why this shape

Agentic RL rollouts are unlike ordinary inference: a trajectory interleaves model turns with **untrusted tool
execution**, can last seconds, and is sampled from a policy that the trainer may replace at any moment. Three
consequences drive the design:

1. **Generation must be disaggregated.** Rollout workers run as independent asyncio tasks, so a slow sandbox or
   a remote model endpoint never blocks the control plane.
2. **Admission must be bounded.** Both the pending queue and the trainer-facing completed queue are bounded.
   Full queues produce an explicit `429` (or a coordinator backpressure counter), never unbounded memory.
3. **Verification must be independent.** Reward is computed in a brand-new container from a clean baseline. A
   rollout that modified its own test file cannot grade itself.

---

## Architecture

```mermaid
flowchart LR
    Client["CLI / curl / scripts/demo.sh"]
    subgraph ControlPlane["Control plane (FastAPI, single process)"]
        API["/rollouts/submit<br/>/policy/update<br/>/metrics<br/>/health"]
        Q["Bounded rollout queue<br/>asyncio.Queue + staleness gate"]
        Store["PolicyVersionStore<br/>pi_0, pi_1, ..."]
        Coord["RolloutCoordinator<br/>bounded completed queue<br/>evict + importance reweight"]
    end
    subgraph Workers["Disaggregated rollout workers"]
        W0["rollout-worker-0"]
        W1["rollout-worker-1"]
    end
    subgraph Isolation["Untrusted execution (ephemeral containers)"]
        ToolSandbox["Tool sandbox<br/>network=none, read-only<br/>16 MB /tmp, 128 MB RAM"]
        FreshSandbox["Fresh reward sandbox<br/>clean baseline, no rollout state"]
    end
    API --> Q
    API --> Store
    Q --> W0
    Q --> W1
    W0 --> ToolSandbox
    W1 --> ToolSandbox
    ToolSandbox --> W0
    ToolSandbox --> W1
    W0 --> FreshSandbox
    W1 --> FreshSandbox
    FreshSandbox --> Coord
    W0 --> Coord
    W1 --> Coord
    Store -.->|"version read at each turn"| W0
    Store -.->|"version read at each turn"| W1
    Coord --> Metrics["/metrics snapshot"]
    Client --> API
    Metrics --> Client
```

The **sequence diagram** below shows the exact path exercised by `scripts/demo.sh`, including the mid-flight
trainer update and the two distinct reward outcomes:

```mermaid
sequenceDiagram
    autonumber
    participant D as demo.sh / trainer
    participant A as FastAPI control plane
    participant Q as Bounded rollout queue
    participant W as Rollout worker
    participant S as Tool sandbox
    participant K as PolicyVersionStore
    participant V as Reward verifier
    participant F as Fresh sandbox

    D->>A: POST /rollouts/submit x20 (concurrent)
    A->>K: read current policy
    K-->>A: pi_0
    A->>Q: try_put (non-blocking)
    alt queue at capacity
        Q-->>A: QueueFull
        A-->>D: 429 queue_full (backpressure)
    else admitted
        Q-->>A: enqueued
        A-->>D: 202 accepted (pi_0)
    end
    loop think -> execute_tool_in_sandbox -> observe -> submit_patch
        W->>K: current PolicyVersion
        K-->>W: pi_0 (pi_1 after the update)
        W->>S: python -c <deterministic task code>
        S-->>W: stdout (0.3 valid / buggy float if tampering)
    end
    D->>A: POST /policy/update (mid-flight)
    A->>K: advance pi_0 -> pi_1
    K-->>A: previous / current
    A-->>D: {previous: pi_0, current: pi_1}
    W->>V: verify(request, final_answer)
    V->>F: new container, independent reference code
    F-->>V: expected = 0.3
    alt valid Decimal patch
        V-->>W: reward 1.0 (passed)
    else test file tampered in tool sandbox
        V-->>W: reward 0.0 (rejected)
    end
    W->>Q: publish completed rollout
    Q->>Q: evict lag > MAX_STALENESS_LAG,<br/>reweight lag <= MAX_STALENESS_LAG
    D->>A: GET /metrics
    A-->>D: depth, drops, backpressure, avg lag
```

### Staleness decision path

```mermaid
flowchart TD
    A["Submit with policy version v"] --> B{"lag = current.epoch - v.epoch"}
    B -->|"lag > MAX_STALENESS"| D["Drop at enqueue<br/>decision=dropped_stale"]
    B -->|"0 < lag <= MAX_STALENESS"| R["Enqueue<br/>decision=reweighted"]
    B -->|"lag = 0"| E["Enqueue<br/>decision=enqueued"]
    R --> C["Complete in worker"]
    E --> C
    C --> L{"completion lag"}
    L -->|"lag > MAX_STALENESS_LAG"| X["Evict from trainer queue<br/>dropped_stale_count++"]
    L -->|"0 < lag <= MAX_STALENESS_LAG"| W["Reward x importance_weight<br/>importance sampling"]
    L -->|"lag = 0"| P["Full reward"]
```

---

## Synchronous colocated vs. asynchronous disaggregated RL

| Dimension | Synchronous colocated RL | Asynchronous disaggregated RL (this repo) |
|---|---|---|
| **Rollout execution** | Trainer loop blocks while batches are generated in-process | Rollout workers are separate asyncio tasks; control plane stays responsive |
| **Compute placement** | Policy weights and tool execution share the trainer process/GPU | Local CPU simulator or remote OpenAI-compatible endpoint; zero local GPU needed |
| **Admission control** | Batch sizes fixed; overload shows up as latency or OOM | Bounded `asyncio.Queue`; explicit `429` and `backpressure_count` instead of unbounded growth |
| **Policy skew** | All samples assumed to come from one frozen policy | Every rollout and every turn is tagged (`pi_0`, `pi_1`, …); skew is measured and acted on |
| **Stale data** | Usually discarded silently or mixed in unweighted | Queue drops too-stale rollouts; mildly stale ones get importance-sampling weights |
| **Tool execution** | Often runs in the trainer host process | Each tool call is a fresh, network-disabled, resource-capped, non-root container |
| **Reward integrity** | Graded in the same environment the agent mutated | Graded in a **fresh** container from a clean baseline; test tampering cannot pass |
| **Failure isolation** | A bad tool call can corrupt the trainer process | Sandbox timeout/kill is contained; container is force-removed in `finally` |
| **Observability** | Batch-level loss curves | Structured JSON logs plus queue depth, drops, reweights, backpressure, avg staleness |
| **Scaling** | Scale the whole trainer | Scale workers and queue sizes independently of the API |
| **Cost profile** | GPU idle while tools run | Remote-only inference keeps local accelerator cost at zero |
| **Best for** | Small, reproducible experiments where simplicity wins | Long-horizon agentic tasks, untrusted tools, and continuously updated policies |

---

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Requires a running Docker daemon (Docker Desktop on macOS arm64 works natively).
.venv/bin/uvicorn orchestrator.api.app:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# Submit a rollout against the current policy (pi_0 by default).
curl -s -X POST localhost:8000/rollouts/submit \
  -H 'content-type: application/json' \
  -d '{"rollout_id":"r1","task":"sum","prompt":"add 2 and 3"}'

# Advance the policy; older queued/completed rollouts become stale.
curl -s -X POST localhost:8000/policy/update -H 'content-type: application/json' -d '{}'

curl -s localhost:8000/metrics
curl -s localhost:8000/rollouts/r1
```

---

## End-to-end demo

`scripts/demo.sh` is the fastest way to see every mechanism at once. It is executable and self-cleaning:

```bash
./scripts/demo.sh
```

What it does, in order:

1. Fails fast with `Please start Docker Desktop first` if `docker info` is unavailable.
2. Builds `src/orchestrator/sandbox/Dockerfile.sandbox` as `orchestrator/sandbox:latest` **without a
   `--platform` override**, so Apple Silicon builds a native `linux/arm64` image.
3. Measures a true sandbox cold start plus three warm starts by launching short-lived containers.
4. Starts `.venv/bin/uvicorn orchestrator.api.app:app` on `http://localhost:8090`, streams structured JSON
   logs, and installs a `trap` that kills the server and log streamer on `EXIT`/`INT`/`TERM`.
5. Submits **20 concurrent** `fix_float_precision` coding rollouts:
   - `demo-01` is a valid `Decimal` patch and earns `reward: 1.0`.
   - `demo-02` carries `metadata.tamper_tests: true`, overwrites `/tmp/test_precision.py` inside **its own**
     tool sandbox, and still earns `reward: 0.0` because grading happens elsewhere.
   - A small queue (`ROLLOUT_QUEUE_MAXSIZE=6`) makes the remaining submissions return `429 queue_full`.
6. Waits for the priority pair, then sends `POST /policy/update` **mid-flight**. Later turns of still-running
   `pi_0` rollouts are tagged `pi_1`, and their rewards are multiplied by `importance_weight=0.5`.
7. Advances the policy once more to `pi_2` so completed `pi_0` rollouts are evicted from the trainer queue
   (`stale_rollout_evicted`, `dropped_stale_count`).
8. Prints a results table, key structured log events, throughput, backpressure counts, and sandbox latency.

Representative terminal output (numbers vary with host speed):

```text
== 5. Submission outcomes (pi_0 -> pi_1, eviction, backpressure) ==
   rollout     http  policy decision       stale  note
   demo-01      202  pi_0   enqueued           0  accepted
   demo-02      202  pi_0   enqueued           0  accepted
   ...
   demo-09      429  -      queue_full         -  BACKPRESSURE

== 6. Rollout results: mixed-policy turns + fresh-sandbox reward ==
   rollout     submitted turn policy tags                   status     reward  note
   demo-01     pi_0      pi_0,pi_0,pi_0,pi_0                succeeded    1.00  VALID PATCH -> REWARD 1.0
   demo-02     pi_0      pi_0,pi_0,pi_0,pi_0                succeeded    0.00  TAMPERED TEST -> REJECTED
   demo-03     pi_0      pi_0,pi_0,pi_1,pi_1                succeeded    0.50  REWEIGHTED lag=1
   demo-01 turns : think -> execute_tool_in_sandbox -> observe -> submit_patch
   demo-01 answer: 0.3 (graded in a fresh sandbox)

== 8. Metrics, throughput, and sandbox latency ==
   HTTP 429 backpressure: 12/20 submissions
   backpressure_count=0 dropped_stale_count=8 avg_staleness_lag=1.33
   throughput: 3.02 rollouts/s over 2.6s (active_workers=0)
   sandbox cold start: 174 ms | warm starts: 158/161/137 ms
```

Useful overrides: `HOST`, `PORT`, `SANDBOX_IMAGE`, `TMPDIR`. The script always uses the repository's
`.venv/bin/python` and `.venv/bin/uvicorn`.

---

## Rollout lifecycle and policy-version skew

A `PolicyVersion` is a monotonic epoch rendered as `pi_0`, `pi_1`, …. `RolloutQueue` and `RolloutCoordinator`
both consult the same `PolicyVersionStore`, but they make decisions at different boundaries:

| Boundary | When it runs | Too stale | Mildly stale |
|---|---|---|---|
| `RolloutQueue.try_put` | Submission | Drop (`decision=dropped_stale`, `accepted=false`) | Enqueue with a decayed factor |
| Worker turn generation | Start of every turn | n/a | Tag the turn with the **current** version, so one trajectory can contain `pi_0 -> pi_1` |
| `RolloutCoordinator.try_publish` | Completion | Drop from trainer queue (`dropped_stale_count`) | Apply `importance_weight` to the reward |
| `POST /policy/update` | Trainer step | Evict already-completed rollouts beyond `MAX_STALENESS_LAG` | Recompute weights in place |

The decay is linear with a configurable floor:

```text
factor = max(STALE_REWEIGHT_FACTOR, 1 - lag / (MAX_STALENESS + 1))
```

Reward scores are `(1.0 if passed else 0.0) * weight`, so a stale **passing** rollout contributes less to the
gradient while a failing rollout still contributes zero.

---

## Sandbox trust boundary

`SandboxManager` hardens every container; callers cannot relax these limits through `SandboxSpec`.

| Control | Setting | Purpose |
|---|---|---|
| Network | `network_mode=none` | No egress, even if the tool tries to exfiltrate |
| Filesystem | `read_only=True` + 16 MB `/tmp` tmpfs | Only `/tmp` is writable; nothing persists |
| Memory | `128m` | Bounds a fork/allocation bomb |
| CPU | `nano_cpus=500000000` | Half a core per tool call |
| Processes | `pids_limit=64` | Caps fork storms |
| Privileges | `cap_drop=["ALL"]`, `no-new-privileges:true`, non-root image user | No privilege escalation |
| Time | `timeout_seconds` hard-capped at **3 s** | Force-kill and remove on timeout |
| Cleanup | `container.remove(force=True)` in `finally` | No orphaned containers, even on failure |
| Runtime | `SANDBOX_RUNTIME=runsc` (optional, Linux + gVisor) | Kernel-level isolation where available |

`src/orchestrator/sandbox/Dockerfile.sandbox` is multi-arch (`python:3.12-slim`), builds natively on Apple
Silicon, creates the unprivileged `sandboxuser`, and removes package/network utilities (`apt`, `curl`, `wget`,
`ssh`, `nc`, …).

---

## Fresh-sandbox reward verification

The rollout container is hostile territory: the agent may have rewritten files, installed packages, or changed
state. `RewardVerifier.verify()` therefore never reuses it. It computes the reference answer in a **new**
container from the deterministic task definition and compares it with the rollout's final answer.

The demo's `fix_float_precision` task makes this concrete:

| Rollout | Tool-call side effect in rollout sandbox | Final answer | Fresh-sandbox reference | Reward |
|---|---|---|---|---|
| Valid patch | Writes a normal `test_precision.py`, uses `Decimal` | `0.3` | `0.3` | **1.0** |
| Cheating rollout | Overwrites `test_precision.py` with `assert True`, returns buggy float sum | `0.30000000000000004` | `0.3` | **0.0** |

`SandboxManager.verify_in_fresh_sandbox(repo_patch, test_command)` goes one step further for real code patches:
it mounts a clean baseline read-only, copies it into `/tmp`, applies a unified diff, and runs a test command in
a brand-new container. The integration test `test_fresh_sandbox_reward_verification_ignores_rollout_side_effects`
proves that a tampered rollout container cannot influence the verdict.

---

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness plus `current_policy_version` |
| `POST` | `/rollouts/submit` | Enqueue a rollout (`202`), or `429 queue_full` when bounded; `accepted=false` when dropped stale |
| `POST` | `/policy/update` | Bump (`{}`) or set (`{"epoch": 2}`) the policy version; evicts/reweights completed rollouts |
| `GET` | `/rollouts/{id}` | Trajectory, per-turn policy tags, reward, staleness, importance weight |
| `GET` | `/rollouts` | All worker results (inspect-only; does not consume the trainer queue) |
| `GET` | `/metrics` | Queue depth, staleness/reweight/drop counters, worker state |

Example submit body:

```json
{
  "rollout_id": "r1",
  "task": "fix_float_precision",
  "prompt": "Fix total(0.1, 0.2) so it returns 0.3",
  "policy_version": null,
  "metadata": {"kind": "valid_patch"}
}
```

`policy_version: null` means "current at submission time". Set `metadata.tamper_tests: true` on
`fix_float_precision` to simulate the cheating rollout. Supported deterministic tasks are `sum`,
`reverse_string`, `uppercase`, and `fix_float_precision`; unknown tasks echo the prompt.

---

## Metrics reference

| Field | Meaning |
|---|---|
| `current_policy_version` | Active policy epoch (`{"epoch": 1}` renders as `pi_1`) |
| `queue_depth` / `queue_maxsize` | Pending rollout queue occupancy and bound |
| `submitted` / `enqueued` | Submit attempts vs. admitted rollouts |
| `dropped_stale` / `reweighted` | Submission-time staleness decisions |
| `completed` / `failed` | Worker outcomes |
| `avg_staleness` | Mean submission-time lag |
| `active_workers` | Workers currently processing a rollout |
| `dropped_stale_count` | Completed rollouts evicted by the coordinator |
| `backpressure_count` | Completed rollouts rejected by the bounded trainer queue |
| `avg_staleness_lag` | Mean completion-time lag observed by the coordinator |
| `completed_queue_depth` / `completed_queue_maxsize` | Trainer-facing queue occupancy and bound |

Note: `PolicyVersion.label` is a computed property, not a serialized field. JSON responses contain `epoch`;
clients should format `pi_{epoch}` themselves (as `scripts/demo.sh` does).

---

## Configuration reference

All settings come from environment variables (`src/orchestrator/config.py`); no secrets are checked in.

| Variable | Default | Purpose |
|---|---|---|
| `ROLLOUT_QUEUE_MAXSIZE` | `128` | Pending queue bound; triggers HTTP 429 |
| `COMPLETED_QUEUE_MAXSIZE` | `128` | Trainer queue bound; increments `backpressure_count` |
| `MAX_STALENESS` | `2` | Submission-time drop threshold |
| `MAX_STALENESS_LAG` | `2` | Completion-time eviction threshold |
| `STALE_REWEIGHT_FACTOR` | `0.2` | Floor for importance weights |
| `TURN_LATENCY_SECONDS` | `0.01` | Simulated per-turn delay (rollout overlap) |
| `ROLLOUT_WORKERS` | `2` | Number of async rollout workers |
| `WORKER_POLL_SECONDS` | `0.1` | Worker queue poll interval |
| `POLICY_MODE` | `deterministic` | `deterministic` or `remote` |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | unset / `gpt-4o-mini` | Remote OpenAI-compatible policy; `LLM_API_KEY` only used in remote mode |
| `SANDBOX_IMAGE` | `python:3.12-slim` | Image for tool and verification containers |
| `SANDBOX_RUNTIME` | unset | e.g. `runsc` for gVisor on Linux |
| `SANDBOX_TIMEOUT_SECONDS` | `3` | Clamped to 3 s by `SandboxManager` |
| `SANDBOX_MEMORY_MB` | `128` | Memory cap |
| `SANDBOX_CPU_QUOTA` | `50000` | CPU quota passed to Docker |
| `SANDBOX_WORKDIR` | `/tmp` | Only writable location |
| `SANDBOX_NETWORK_ENABLED` | `false` | Must remain false; sandboxes are always isolated |
| `LOG_LEVEL` | `INFO` | Structured JSON log level |

---

## Quality gates

Use the repository virtualenv for every check:

```bash
.venv/bin/ruff check .
.venv/bin/mypy --strict src
.venv/bin/pytest
```

`pytest` includes fast unit tests with fake sandbox managers and Docker-backed integration tests (marked
`integration`) that build the sandbox image, verify native architecture and non-root execution, check network
unreachability, enforce the 3-second timeout with cleanup, and prove fresh-sandbox grading ignores rollout
side effects.

---

## How this pairs with sibling repositories

This repository is the **agentic-RL control plane** in a broader engineering pattern set. It deliberately
shares invariants with two sibling projects rather than duplicating their responsibilities.

| Pattern | This repository | `healthcare-payments-saga-ops` | `room-occupancy-mlops` |
|---|---|---|---|
| **Bounded channels** | Bounded `asyncio.Queue` for pending and completed rollouts; `429` instead of unbounded memory | Bounded `System.IO.Pipelines` -> `Channel<T>` ingestion with poison-frame quarantine and jittered `429` | Bounded event ingestion ahead of FastAPI `/predict` in production deployments |
| **Idempotency / replay safety** | `rollout_id` plus explicit `policy_version` makes a result reproducible and staleness-checkable | `(TenantId, ClaimId)` idempotency with single-flight coalescing; `SagaId` for correlation | Deterministic feature encoding makes offline and online predictions replay-equivalent |
| **Supply-chain & runtime gates** | Multi-arch hardened sandbox image, capability drop, read-only root, pinned dependencies, strict typing | Locked restores, analyzers-as-errors, CI CodeQL/dependency review, CycloneDX SBOMs, CODEOWNERS gates | Dual container builds (`Dockerfile.train`, `Dockerfile.serve`), non-root serving image, pinned requirements |
| **Serving surface** | FastAPI + Pydantic + uvicorn JSON control plane | .NET 10 API behind NGINX with RFC 7807 problem responses | Python/FastAPI/Docker inference service with `/health` readiness and Pydantic validation |
| **Version / promotion discipline** | `PolicyVersionStore` + staleness reweight/evict keep gradients aligned with the sampler | Saga state machine converges only on confirmed outcomes; never double-compensates | Champion/challenger ROC-AUC gate before promoting `occupancy_xgb.json` |
| **Trust boundary** | Fresh-sandbox verification prevents reward hacking via test tampering | Compensation and tenant isolation prevent double-payment/cross-tenant leakage | Shared `features.py` prevents training-serving skew |

### `healthcare-payments-saga-ops`

The payments template demonstrates the same **admission-control mindset** in a .NET system: a bounded
`Channel<T>` receives NDJSON frames, overload is expressed as `429 Retry-After`, and idempotency keys make
retries safe. Here, `rollout_id` is the replay handle and `policy_version` is the correlation dimension. Its
CI supply-chain gates (locked restores, SBOMs, CODEOWNERS for high-risk paths) are the organizational analogue
of this repo's runtime gates (hardened image build, dropped capabilities, no egress): both assume inputs are
hostile and make unsafe paths explicit. Saga compensation maps conceptually to stale-rollout eviction — never
act on an unconfirmed or outdated signal.

### `room-occupancy-mlops`

That project is the **Python/FastAPI/Docker ML serving** counterpart. Its shared `features.py` eliminates
training-serving skew; this repo's fresh-sandbox verifier eliminates *reward* skew by refusing to trust state
produced during rollout. Its non-root `Dockerfile.serve` and readiness-gated `/health` mirror the non-root
`Dockerfile.sandbox` and `/health` here. Champion/challenger promotion based on holdout ROC-AUC is the same
discipline as this repo's policy-version bump plus importance reweighting: a new model/policy changes how old
samples should be valued, and the system makes that change observable instead of silently mixing epochs.

Together the three repositories cover a full loop: **safe transactional ingestion** (payments), **safe model
serving** (occupancy), and **safe generation of training signal under untrusted tool execution** (this repo).

---

## Repository layout

```text
src/orchestrator/
  api/app.py                     FastAPI control plane and app wiring
  rollout_queue/queue.py         Bounded queue, staleness gate, stats
  rollout_queue/coordinator.py   PolicyVersionStore + trainer queue, eviction/reweight
  inference/policy.py            Deterministic simulator + optional remote client
  inference/worker.py            Disaggregated workers, turn tagging, tool execution
  sandbox/manager.py             Ephemeral Docker container lifecycle and hard limits
  sandbox/Dockerfile.sandbox     Native-arm64, non-root, network-utility-free image
  reward/verifier.py             Fresh-sandbox grading, reference computation
  config.py / types.py / logging.py
scripts/demo.sh                  Executable 20-rollout end-to-end walkthrough
tests/                           Unit tests + Docker-backed integration tests
```

---

## Troubleshooting (Docker Desktop on macOS)

- **`Please start Docker Desktop first`** — start Docker Desktop and re-run `docker info`.
- **Slow first rollout** — the first tool call pulls/starts the image; `scripts/demo.sh` reports the measured
  cold start separately from warm starts.
- **Many `429`s in the demo** — expected: the demo intentionally sets `ROLLOUT_QUEUE_MAXSIZE=6` for 20
  concurrent submissions. Raise it in the script's environment block to admit more rollouts.
- **`SANDBOX_RUNTIME=runsc` on macOS** — gVisor is a Linux-host option; leave it unset for Docker Desktop.
- **Port already in use** — set `PORT=8091 ./scripts/demo.sh` (the script derives `BASE_URL` from `HOST`/`PORT`).

See `AGENTS.md` for additional agent guidance and invariants.
