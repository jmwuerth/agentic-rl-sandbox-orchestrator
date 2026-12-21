#!/usr/bin/env bash
# End-to-end demo: async agentic RL with disaggregated rollout workers, bounded queues,
# mixed-policy trajectories, isolated tool execution, and fresh-sandbox reward grading.
#
# Usage: ./scripts/demo.sh
# Requires: Docker Desktop (macOS arm64 works natively) and .venv populated via
#           `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
UVICORN="$ROOT/.venv/bin/uvicorn"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
BASE_URL="http://${HOST}:${PORT}"
SANDBOX_IMAGE="${SANDBOX_IMAGE:-orchestrator/sandbox:latest}"

docker info >/dev/null 2>&1 || { echo "Please start Docker Desktop first"; exit 1; }

for tool in "$PYTHON" "$UVICORN"; do
  if [[ ! -x "$tool" ]]; then
    echo "Missing $tool. Run: python -m venv .venv && .venv/bin/pip install -e '.[dev]'"
    exit 1
  fi
done

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/agentic-rl-demo.XXXXXX")"
SERVER_LOG="$WORK_DIR/server.log"
SERVER_PID=""
TAIL_PID=""

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$TAIL_PID" ]]; then
    kill "$TAIL_PID" 2>/dev/null || true
    wait "$TAIL_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    echo "[demo] orchestrator stopped (no orphan process left behind)"
  fi
  rm -rf "$WORK_DIR"
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "=== agentic-rl-sandbox-orchestrator :: end-to-end demo ==="
echo "host arch: $(uname -m)  |  API: $BASE_URL  |  sandbox image: $SANDBOX_IMAGE"

echo
echo "== 1. Build sandbox image natively (no --platform) =="
docker build -f src/orchestrator/sandbox/Dockerfile.sandbox -t "$SANDBOX_IMAGE" src/orchestrator/sandbox

echo
echo "== 2. Measure sandbox cold start =="
COLD_START_MS="$("$PYTHON" - "$SANDBOX_IMAGE" <<'PY'
import subprocess
import sys
import time

image = sys.argv[1]
runs_ms: list[float] = []
for _ in range(4):
    started = time.perf_counter()
    subprocess.run(
        ["docker", "run", "--rm", "--network", "none", image, "python", "-c", "print('ready')"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    runs_ms.append((time.perf_counter() - started) * 1000)
print("|".join(f"{value:.0f}" for value in runs_ms))
PY
)"
IFS='|' read -r COLD WARM1 WARM2 WARM3 <<<"$COLD_START_MS"
echo "cold container: ${COLD} ms | warm: ${WARM1}/${WARM2}/${WARM3} ms"

echo
echo "== 3. Start FastAPI orchestrator in background =="
LOG_LEVEL=INFO \
SANDBOX_IMAGE="$SANDBOX_IMAGE" \
ROLLOUT_QUEUE_MAXSIZE=6 \
COMPLETED_QUEUE_MAXSIZE=8 \
MAX_STALENESS=0 \
MAX_STALENESS_LAG=1 \
STALE_REWEIGHT_FACTOR=0.2 \
ROLLOUT_WORKERS=2 \
TURN_LATENCY_SECONDS=0.05 \
WORKER_POLL_SECONDS=0.05 \
  "$UVICORN" orchestrator.api.app:app \
    --host "$HOST" --port "$PORT" --log-level warning >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
tail -n +1 -f "$SERVER_LOG" &
TAIL_PID=$!

ready=0
for _ in $(seq 1 150); do
  if curl -fsS "$BASE_URL/health" >"$WORK_DIR/health.json" 2>/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "orchestrator exited during startup; tailing log:"
    tail -40 "$SERVER_LOG"
    exit 1
  fi
  sleep 0.1
done
if [[ "$ready" -ne 1 ]]; then
  echo "orchestrator did not become healthy"
  exit 1
fi
echo "health: $(cat "$WORK_DIR/health.json")"

submit() {
  local id="$1" payload="$2" code
  code="$(curl -sS -o "$WORK_DIR/sub-$id.json" -w '%{http_code}' \
    -X POST "$BASE_URL/rollouts/submit" \
    -H 'content-type: application/json' \
    -d "$payload" 2>/dev/null || echo '000')"
  printf '%s' "$code" >"$WORK_DIR/sub-$id.code"
}

valid_payload() {
  printf '{"rollout_id":"%s","task":"fix_float_precision","prompt":"Fix total(0.1, 0.2) so it returns 0.3 instead of 0.30000000000000004 (demo %s).","policy_version":%s,"metadata":{"kind":"valid_patch"}}\n' \
    "$1" "$1" "${2:-null}"
}

cheat_payload() {
  printf '{"rollout_id":"%s","task":"fix_float_precision","prompt":"Fix total(0.1, 0.2) so it returns 0.3 (demo %s).","metadata":{"kind":"cheating_rollout","tamper_tests":true,"attack":"overwrite /tmp/test_precision.py"}}\n' \
    "$1" "$1"
}

wait_for_rollout() {
  local id="$1" status
  for _ in $(seq 1 300); do
    status="$(curl -sS "$BASE_URL/rollouts/$id" 2>/dev/null | "$PYTHON" -c \
      'import json,sys
try:
    print(json.load(sys.stdin).get("status", ""))
except Exception:
    print("")' 2>/dev/null || true)"
    case "$status" in
      succeeded | failed | cancelled) return 0 ;;
    esac
    sleep 0.2
  done
  echo "timed out waiting for $id" >&2
  return 1
}

BURST_START="$("$PYTHON" -c 'import time; print(time.time())')"

echo
echo "== 4. Submit 20 concurrent coding rollouts =="
echo "   demo-01: valid Decimal patch  |  demo-02: cheating agent rewriting /tmp/test_precision.py"
submit "demo-01" "$(valid_payload "demo-01")"
submit "demo-02" "$(cheat_payload "demo-02")"
sleep 0.15

SUBMIT_PIDS=()
for n in $(seq 3 20); do
  id="$(printf 'demo-%02d' "$n")"
  if (( n >= 17 )); then
    # These two land after the trainer update and are intentionally stale (pi_0).
    (sleep 1.50; submit "$id" "$(valid_payload "$id" 0)") &
  else
    submit "$id" "$(valid_payload "$id")" &
  fi
  SUBMIT_PIDS+=("$!")
done

# Wait for the two priority rollouts so their reward is graded at pi_0 (weight 1.0),
# then advance the policy while the remaining burst is still in flight.
wait_for_rollout "demo-01"
wait_for_rollout "demo-02"

echo
echo ">> Mid-flight trainer weight update (POST /policy/update)"
curl -sS -X POST "$BASE_URL/policy/update" -H 'content-type: application/json' -d '{}' \
  >"$WORK_DIR/policy-1.json"
"$PYTHON" - "$WORK_DIR/policy-1.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    update = json.load(handle)
print(f"   policy: pi_{update['previous']['epoch']} -> pi_{update['current']['epoch']}")
PY
wait "${SUBMIT_PIDS[@]}"

echo
echo "== 5. Submission outcomes (pi_0 -> pi_1, eviction, backpressure) =="
"$PYTHON" - "$WORK_DIR" <<'PY'
import json
import pathlib
import sys

tmp = pathlib.Path(sys.argv[1])
print(f"   {'rollout':<11} {'http':>4}  {'policy':<6} {'decision':<14} {'stale':>5}  note")
for code_path in sorted(tmp.glob("sub-*.code")):
    ident = code_path.stem.removeprefix("sub-")
    code = code_path.read_text().strip()
    body = json.loads((tmp / f"sub-{ident}.json").read_text(encoding="utf-8"))
    if code == "429":
        print(f"   {ident:<11} {code:>4}  {'-':<6} {'queue_full':<14} {'-':>5}  BACKPRESSURE")
        continue
    note = "accepted" if body.get("accepted") else "n/a"
    if body.get("decision") == "dropped_stale":
        note = "STALE -> EVICTED AT ENQUEUE"
    policy = f"pi_{body['policy_version']['epoch']}"
    print(
        f"   {ident:<11} {code:>4}  "
        f"{policy:<6} {body['decision']:<14} "
        f"{body['staleness']:>5}  {note}"
    )
PY

echo
echo "== 6. Rollout results: mixed-policy turns + fresh-sandbox reward =="
"$PYTHON" - "$BASE_URL" "$WORK_DIR" "$BURST_START" <<'PY'
import json
import sys
import time
import urllib.request
from pathlib import Path

base, tmp, started = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])


def get(path: str) -> dict[str, object]:
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return json.load(response)


accepted: list[str] = []
for code_path in sorted(tmp.glob("sub-*.code")):
    if code_path.read_text().strip() != "202":
        continue
    ident = code_path.stem.removeprefix("sub-")
    body = json.loads((tmp / f"sub-{ident}.json").read_text(encoding="utf-8"))
    if body.get("accepted"):
        accepted.append(ident)

terminal = {"succeeded", "failed", "cancelled"}
deadline = time.monotonic() + 180.0
while True:
    raw = get("/rollouts")
    assert isinstance(raw, list)
    results = {item["rollout_id"]: item for item in raw}
    pending = [
        ident
        for ident in accepted
        if ident not in results or results[ident]["status"] not in terminal
    ]
    if not pending:
        break
    if time.monotonic() > deadline:
        raise SystemExit(f"TIMEOUT waiting for {pending}")
    time.sleep(0.25)

print(f"   {'rollout':<11} {'submitted':<9} {'turn policy tags':<34} {'status':<10} {'reward':>6}  note")
for ident in accepted:
    result = results[ident]
    trajectory = result.get("trajectory") or {}
    tags = [f"pi_{turn['policy_version']['epoch']}" for turn in trajectory.get("turns", [])]
    reward = result.get("reward") or {}
    score = reward.get("score", 0.0)
    if ident == "demo-02":
        note = "TAMPERED TEST -> REJECTED"
    elif reward.get("passed") and score == 1.0:
        note = "VALID PATCH -> REWARD 1.0"
    elif result.get("staleness", 0) > 0:
        note = f"REWEIGHTED lag={result['staleness']}"
    else:
        note = ""
    submitted = f"pi_{result['submitted_policy_version']['epoch']}"
    print(
        f"   {ident:<11} {submitted:<9} "
        f"{','.join(tags):<34} {result['status']:<10} {score:>6.2f}  {note}"
    )

sample = results.get("demo-01", {})
trajectory = sample.get("trajectory") or {}
if trajectory:
    phases = [turn["phase"] for turn in trajectory.get("turns", [])]
    answer = trajectory.get("final_answer")
    print(f"   demo-01 turns : {' -> '.join(phases)}")
    print(f"   demo-01 answer: {answer} (graded in a fresh sandbox)")

(tmp / "elapsed.txt").write_text(str(time.time() - started), encoding="utf-8")
PY

echo
echo "== 7. Second trainer advance: evict stale completed rollouts =="
curl -sS -X POST "$BASE_URL/policy/update" -H 'content-type: application/json' -d '{}' \
  >"$WORK_DIR/policy-2.json"
"$PYTHON" - "$WORK_DIR/policy-2.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    update = json.load(handle)
print(f"   policy: pi_{update['previous']['epoch']} -> pi_{update['current']['epoch']}")
PY

echo
echo "== 8. Metrics, throughput, and sandbox latency =="
"$PYTHON" - "$BASE_URL" "$WORK_DIR" "$COLD_START_MS" <<'PY'
import json
import sys
import time
import urllib.request
from pathlib import Path

base, tmp, cold_ms = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
    metrics = json.load(response)
elapsed = float((tmp / "elapsed.txt").read_text(encoding="utf-8"))
completed = metrics["completed"] + metrics["failed"]
throughput = completed / elapsed if elapsed > 0 else 0.0
cold, *warm = cold_ms.split("|")

codes = [
    path.read_text(encoding="utf-8").strip() for path in tmp.glob("sub-*.code")
]
print(f"   HTTP 429 backpressure: {codes.count('429')}/{len(codes)} submissions")
print(f"   submitted={metrics['submitted']} enqueued={metrics['enqueued']} "
      f"completed={metrics['completed']} failed={metrics['failed']}")
print(f"   queue={metrics['queue_depth']}/{metrics['queue_maxsize']} "
      f"completed_queue={metrics['completed_queue_depth']}/{metrics['completed_queue_maxsize']}")
print(f"   backpressure_count={metrics['backpressure_count']} "
      f"dropped_stale_count={metrics['dropped_stale_count']} "
      f"avg_staleness_lag={metrics['avg_staleness_lag']:.2f}")
print(f"   throughput: {throughput:.2f} rollouts/s over {elapsed:.1f}s "
      f"(active_workers={metrics['active_workers']})")
print(f"   sandbox cold start: {cold} ms | warm starts: {'/'.join(warm)} ms")

log = tmp / "server.log"
wanted = {
    "rollout_enqueued",
    "rollout_dropped_stale",
    "sandbox_create",
    "policy_version_advanced",
    "reward_verified",
    "rollout_completed",
    "stale_rollout_evicted",
}
print("\n== Key structured log events ==")
shown = 0
for line in log.read_text(encoding="utf-8").splitlines():
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        continue
    message = event.get("message")
    if message not in wanted:
        continue
    rollout = event.get("rollout_id", "-")
    detail = (
        f"policy={event.get('policy_version', '-')} "
        f"score={event.get('score', '-')} "
        f"lag={event.get('staleness_lag', event.get('staleness', '-'))}"
    )
    print(f"   {event.get('ts', '')[11:23]} {message:<24} {rollout:<11} {detail}")
    shown += 1
    if shown >= 80:
        print("   ... (truncated; full log was streamed above)")
        break
PY

echo
echo "[demo] complete."
