from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import docker
from docker.errors import DockerException

from orchestrator.logging import get_logger

log = get_logger(__name__)

DEFAULT_SANDBOX_IMAGE = "python:3.12-slim"
TOOL_CALL_TIMEOUT_SECONDS = 3
SANDBOX_MEMORY_MB = 128
SANDBOX_NANO_CPUS = 500_000_000
SANDBOX_PIDS_LIMIT = 64
SANDBOX_TMPFS_SPEC = "rw,size=16m"
SANDBOX_TMPFS = {"/tmp": SANDBOX_TMPFS_SPEC}


class DockerContainer(Protocol):
    id: str

    def start(self) -> None: ...
    def wait(self, timeout: int | None = None) -> dict[str, Any]: ...
    def logs(self, stdout: bool = True, stderr: bool = True) -> bytes: ...
    def remove(self, force: bool = True) -> None: ...


class DockerContainersClient(Protocol):
    def create(self, image: str, command: list[str], **kwargs: Any) -> DockerContainer: ...


class DockerImagesClient(Protocol):
    def get(self, name: str) -> object: ...
    def pull(self, repository: str) -> object: ...


class DockerClient(Protocol):
    @property
    def containers(self) -> DockerContainersClient: ...

    @property
    def images(self) -> DockerImagesClient: ...


@dataclass(frozen=True)
class SandboxSpec:
    """Specification for an ephemeral tool-execution sandbox.

    Blast-radius limits are fixed by SandboxManager and cannot be relaxed through
    this spec. Runtime is selected from SANDBOX_RUNTIME unless overridden here.
    """

    image: str = DEFAULT_SANDBOX_IMAGE
    command: list[str] | None = None
    workdir: str = "/tmp"
    env: dict[str, str] | None = None
    labels: dict[str, str] | None = None
    runtime: str | None = None
    timeout_seconds: int = TOOL_CALL_TIMEOUT_SECONDS
    volumes: dict[str, dict[str, str]] | None = None
    # Retained for call-site compatibility; the manager enforces the hard limits above.
    network_enabled: bool = False
    memory_mb: int = SANDBOX_MEMORY_MB
    cpu_quota: int = 50_000


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int
    container_id: str | None


class SandboxError(RuntimeError):
    pass


def _runtime_from_env() -> str | None:
    runtime = os.getenv("SANDBOX_RUNTIME")
    return runtime.strip() or None if runtime is not None else None


def _encode_env(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _split_docker_logs(raw: bytes) -> tuple[str, str]:
    """Decode Docker's 8-byte multiplexed log frames when present."""
    stdout = bytearray()
    stderr = bytearray()
    index = 0
    while index < len(raw):
        if index + 8 > len(raw):
            stdout.extend(raw[index:])
            break
        stream = raw[index]
        size = int.from_bytes(raw[index + 4 : index + 8], "big")
        if stream not in (1, 2) or index + 8 + size > len(raw):
            stdout.extend(raw[index:])
            break
        payload = raw[index + 8 : index + 8 + size]
        (stdout if stream == 1 else stderr).extend(payload)
        index += 8 + size
    return (
        bytes(stdout).decode("utf-8", errors="replace"),
        bytes(stderr).decode("utf-8", errors="replace"),
    )


class SandboxManager:
    """Creates ephemeral Docker containers for untrusted tool execution.

    Every container is network-disabled, read-only except for a 16 MB /tmp tmpfs,
    CPU/memory/PID limited, and stripped of Linux capabilities. A container is
    force-removed in ``finally`` even when a tool call times out. On Linux hosts,
    set ``SANDBOX_RUNTIME=runsc`` for gVisor kernel isolation; Docker Desktop's
    default runtime is used when it is unset.
    """

    def __init__(
        self,
        client: DockerClient | None = None,
        *,
        runtime: str | None = None,
        repo_root: Path | str | None = None,
        verification_image: str = DEFAULT_SANDBOX_IMAGE,
    ) -> None:
        self._client = client
        self.runtime = runtime if runtime is not None else _runtime_from_env()
        self.repo_root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[3]
        )
        self.verification_image = verification_image

    def _client_or_env(self) -> DockerClient:
        if self._client is not None:
            return self._client
        try:
            return cast(DockerClient, docker.from_env())
        except (DockerException, OSError) as exc:
            raise SandboxError(f"Failed to connect to Docker daemon: {exc}") from exc

    def ensure_image(self, image: str) -> None:
        client = self._client_or_env()
        try:
            client.images.get(image)
            return
        except DockerException as exc:
            log.info("sandbox_image_pull", extra={"image": image, "reason": str(exc)})
        try:
            client.images.pull(image)
        except DockerException as exc:
            raise SandboxError(f"Failed to pull sandbox image {image}: {exc}") from exc

    def run(self, spec: SandboxSpec) -> SandboxResult:
        """Run a command in an ephemeral container and return the result."""
        if not spec.command:
            raise ValueError("SandboxSpec.command is required")
        if spec.network_enabled:
            raise ValueError(
                "Sandboxes are always network-isolated; network_enabled is unsupported"
            )
        if spec.timeout_seconds <= 0:
            raise ValueError("SandboxSpec.timeout_seconds must be positive")
        if not (spec.workdir == "/tmp" or spec.workdir.startswith("/tmp/")):
            raise ValueError("Sandbox workdir must be /tmp (the only writable mount)")

        client = self._client_or_env()
        self.ensure_image(spec.image)
        timeout_seconds = min(spec.timeout_seconds, TOOL_CALL_TIMEOUT_SECONDS)
        labels = {
            "orchestrator.component": "sandbox",
            "orchestrator.ephemeral": "true",
            **(spec.labels or {}),
        }
        create_kwargs: dict[str, Any] = {
            "environment": spec.env or {},
            "working_dir": spec.workdir,
            "labels": labels,
            "network_mode": "none",
            "read_only": True,
            "tmpfs": SANDBOX_TMPFS,
            "mem_limit": f"{SANDBOX_MEMORY_MB}m",
            "nano_cpus": SANDBOX_NANO_CPUS,
            "pids_limit": SANDBOX_PIDS_LIMIT,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "detach": True,
            "stdin_open": False,
            "tty": False,
            "auto_remove": False,
        }
        runtime = spec.runtime or self.runtime
        if runtime:
            create_kwargs["runtime"] = runtime
        if spec.volumes:
            create_kwargs["volumes"] = spec.volumes

        container: DockerContainer | None = None
        start = time.monotonic()
        timed_out = False
        exit_code = 1
        stdout = ""
        stderr = ""
        try:
            log.info(
                "sandbox_create",
                extra={
                    "image": spec.image,
                    "runtime": runtime,
                    "network_mode": "none",
                    "timeout_seconds": timeout_seconds,
                },
            )
            container = client.containers.create(spec.image, spec.command, **create_kwargs)
            container.start()
            try:
                wait_result = container.wait(timeout=timeout_seconds)
                exit_code = int(wait_result.get("StatusCode", 1))
            except Exception:
                # The SDK surfaces wait timeouts as transport errors; any wait failure
                # after start is treated as a hard timeout and the container is killed.
                timed_out = True
                exit_code = 124
            try:
                stdout, stderr = _split_docker_logs(container.logs(stdout=True, stderr=True) or b"")
            except DockerException as exc:
                log.warning("sandbox_logs_unavailable", extra={"reason": str(exc)})

            return SandboxResult(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                duration_ms=int((time.monotonic() - start) * 1000),
                container_id=container.id,
            )
        except (DockerException, OSError) as exc:
            raise SandboxError(f"Sandbox execution failed: {exc}") from exc
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception as exc:
                    log.warning(
                        "sandbox_remove_failed",
                        extra={"container_id": container.id, "reason": str(exc)},
                    )

    def verify_in_fresh_sandbox(
        self,
        repo_patch: str,
        test_command: str,
        *,
        image: str | None = None,
        timeout_seconds: int = TOOL_CALL_TIMEOUT_SECONDS,
    ) -> SandboxResult:
        """Grade ``repo_patch`` in a brand-new container from a clean repo snapshot.

        The baseline tree is mounted read-only and copied into the container's /tmp
        tmpfs before the patch is applied. No state from a rollout container is
        reused, so test-file tampering in that container cannot affect grading.
        """
        if not test_command.strip():
            raise ValueError("test_command is required")
        if not self.repo_root.is_dir():
            raise SandboxError(f"Repository root does not exist: {self.repo_root}")

        spec = SandboxSpec(
            image=image or self.verification_image,
            command=["python", "-c", _BOOTSTRAP_SOURCE],
            workdir="/tmp",
            env={
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "SANDBOX_APPLIER_B64": _encode_env(_PATCH_APPLIER_SOURCE),
                "SANDBOX_PATCH_B64": _encode_env(repo_patch),
                "SANDBOX_TEST_COMMAND_B64": _encode_env(test_command),
            },
            labels={
                "orchestrator.role": "reward-verifier",
                "orchestrator.fresh_sandbox": "true",
                "orchestrator.patch_verification": "true",
            },
            timeout_seconds=timeout_seconds,
            volumes={str(self.repo_root): {"bind": "/baseline", "mode": "ro"}},
        )
        return self.run(spec)


_PATCH_APPLIER_SOURCE = """\
from __future__ import annotations

import re
from pathlib import Path

_HUNK_RE = re.compile(r"^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@")


def _clean_path(raw: str) -> str | None:
    path = raw.split("\\t", 1)[0].strip()
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def _safe_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"unsafe patch path: {relative}")
    return candidate


def apply_patch(patch_text: str, root: Path) -> None:
    root = root.resolve()
    lines = patch_text.splitlines()
    index = 0
    while index < len(lines):
        if not lines[index].startswith("--- "):
            index += 1
            continue
        old_path = _clean_path(lines[index][4:])
        if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
            raise ValueError("malformed patch: missing +++ header")
        new_path = _clean_path(lines[index + 1][4:])
        index += 2
        hunks: list[tuple[int, int, list[str]]] = []
        while index < len(lines) and lines[index].startswith("@@"):
            match = _HUNK_RE.match(lines[index])
            if match is None:
                raise ValueError("malformed hunk header")
            old_start = int(match.group(1))
            old_count = 1 if match.group(2) is None else int(match.group(2))
            index += 1
            body: list[str] = []
            while index < len(lines) and not lines[index].startswith(
                ("@@ ", "diff ", "--- ")
            ):
                if not lines[index].startswith("\\\\"):
                    body.append(lines[index])
                index += 1
            hunks.append((old_start, old_count, body))
        if not hunks:
            raise ValueError("patch contains no hunks")
        source_name = old_path if old_path is not None else new_path
        target_name = new_path if new_path is not None else old_path
        if source_name is None or target_name is None:
            raise ValueError("patch has no file path")
        source = _safe_path(root, source_name)
        target = _safe_path(root, target_name)
        original = source.read_text().splitlines() if source.exists() else []
        for old_start, old_count, body in reversed(hunks):
            start = old_start - 1
            if start < 0 or start > len(original):
                raise ValueError("hunk starts outside file")
            updated: list[str] = []
            consumed = 0
            for line in body:
                marker, value = line[0], line[1:]
                if marker == "+":
                    updated.append(value)
                elif marker in {" ", "-"}:
                    position = start + consumed
                    if position >= len(original) or original[position] != value:
                        raise ValueError("patch context mismatch")
                    if marker == " ":
                        updated.append(value)
                    consumed += 1
                else:
                    raise ValueError("malformed hunk line")
            if consumed != old_count:
                raise ValueError("hunk line count mismatch")
            original[start : start + consumed] = updated
        if new_path is None:
            source.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\\n".join(original) + ("\\n" if original else ""))
"""

_BOOTSTRAP_SOURCE = """\
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _write(name: str, key: str) -> None:
    Path(name).write_bytes(base64.b64decode(os.environ[key]))


_write("/tmp/apply_patch.py", "SANDBOX_APPLIER_B64")
_write("/tmp/patch.diff", "SANDBOX_PATCH_B64")
_write("/tmp/test_command.sh", "SANDBOX_TEST_COMMAND_B64")
shutil.copytree(
    "/baseline",
    "/tmp/repo",
    ignore=shutil.ignore_patterns(
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    ),
)
sys.path.insert(0, "/tmp")
from apply_patch import apply_patch  # noqa: E402

apply_patch(Path("/tmp/patch.diff").read_text(), Path("/tmp/repo"))
completed = subprocess.run(["/bin/sh", "/tmp/test_command.sh"], cwd="/tmp/repo", check=False)
raise SystemExit(completed.returncode)
"""
