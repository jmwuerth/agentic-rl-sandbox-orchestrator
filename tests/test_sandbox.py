from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import docker
import pytest

from orchestrator.sandbox.manager import (
    SANDBOX_NANO_CPUS,
    SANDBOX_PIDS_LIMIT,
    TOOL_CALL_TIMEOUT_SECONDS,
    SandboxManager,
    SandboxSpec,
)

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE_DIR = ROOT / "src" / "orchestrator" / "sandbox"
TEST_IMAGE_TAG = "orchestrator-sandbox-test:latest"


class FakeContainer:
    id = "fake-container"

    def __init__(self) -> None:
        self.removed = False
        self.wait_timeout: int | None = None

    def start(self) -> None:
        return None

    def wait(self, timeout: int | None = None) -> dict[str, Any]:
        self.wait_timeout = timeout
        return {"StatusCode": 0}

    def logs(self, stdout: bool = True, stderr: bool = True) -> bytes:
        return b"ok\n" if stdout else b""

    def remove(self, force: bool = True) -> None:
        assert force is True
        self.removed = True


class FakeContainers:
    def __init__(self, container: FakeContainer) -> None:
        self.container = container
        self.create_kwargs: dict[str, Any] = {}

    def create(self, image: str, command: list[str], **kwargs: Any) -> FakeContainer:
        assert image
        assert command
        self.create_kwargs = kwargs
        return self.container


class FakeImages:
    def get(self, name: str) -> object:
        return object()

    def pull(self, repository: str) -> object:
        assert repository
        return object()


class FakeDockerClient:
    def __init__(self) -> None:
        self.container = FakeContainer()
        self.containers = FakeContainers(self.container)
        self.images = FakeImages()


@pytest.fixture(scope="module")
def docker_client() -> Iterator[Any]:
    try:
        client = docker.from_env()
        client.ping()
    except Exception as exc:
        pytest.skip(f"Docker daemon unavailable: {exc}")
    yield client
    client.close()


@pytest.fixture(scope="module")
def sandbox_image(docker_client: Any) -> Iterator[str]:
    try:
        docker_client.images.build(
            path=str(DOCKERFILE_DIR),
            dockerfile="Dockerfile.sandbox",
            tag=TEST_IMAGE_TAG,
            rm=True,
            pull=False,
        )
    except Exception as exc:
        pytest.skip(f"Could not build sandbox image: {exc}")
    yield TEST_IMAGE_TAG
    docker_client.images.remove(TEST_IMAGE_TAG, force=True)


def test_hardened_create_kwargs_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SANDBOX_RUNTIME", raising=False)
    fake = FakeDockerClient()
    manager = SandboxManager(client=fake)

    result = manager.run(SandboxSpec(command=["python", "-c", "print('ok')"]))

    assert result.exit_code == 0
    assert result.stdout == "ok\n"
    assert fake.container.removed is True
    kwargs = fake.containers.create_kwargs
    assert kwargs["network_mode"] == "none"
    assert "network_disabled" not in kwargs
    assert kwargs["read_only"] is True
    assert kwargs["tmpfs"] == {"/tmp": "rw,size=16m"}
    assert kwargs["mem_limit"] == "128m"
    assert kwargs["nano_cpus"] == SANDBOX_NANO_CPUS
    assert kwargs["pids_limit"] == SANDBOX_PIDS_LIMIT
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["auto_remove"] is False
    assert "runtime" not in kwargs


def test_runtime_defaults_to_none_and_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SANDBOX_RUNTIME", raising=False)
    default_fake = FakeDockerClient()
    assert SandboxManager(client=default_fake).runtime is None

    monkeypatch.setenv("SANDBOX_RUNTIME", "runsc")
    runsc_fake = FakeDockerClient()
    manager = SandboxManager(client=runsc_fake)
    manager.run(SandboxSpec(command=["python", "-c", "print('ok')"]))
    assert manager.runtime == "runsc"
    assert runsc_fake.containers.create_kwargs["runtime"] == "runsc"


def test_timeout_is_hard_capped_at_three_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeDockerClient()
    manager = SandboxManager(client=fake)
    result = manager.run(SandboxSpec(command=["python", "-c", "print('ok')"], timeout_seconds=60))
    assert result.timed_out is False
    assert fake.container.wait_timeout == TOOL_CALL_TIMEOUT_SECONDS
    assert fake.container.removed is True


@pytest.mark.integration
def test_sandbox_image_is_native_nonroot_without_network_utilities(
    docker_client: Any, sandbox_image: str
) -> None:
    aliases = {"aarch64": "arm64", "amd64": "x86_64"}

    def normalized(value: str) -> str:
        return aliases.get(value, value)

    inspect = docker_client.api.inspect_image(sandbox_image)
    assert normalized(inspect["Architecture"]) == normalized(docker_client.info()["Architecture"])

    manager = SandboxManager(client=docker_client)
    result = manager.run(
        SandboxSpec(
            image=sandbox_image,
            command=[
                "/bin/sh",
                "-c",
                "id -u; command -v curl || true; "
                "command -v wget || true; command -v apt-get || true",
            ],
        )
    )

    assert result.exit_code == 0
    lines = [line for line in result.stdout.splitlines() if line]
    assert int(lines[0]) != 0
    assert lines[1:] == []


@pytest.mark.integration
def test_network_is_unreachable(docker_client: Any, sandbox_image: str) -> None:
    manager = SandboxManager(client=docker_client)
    probe = (
        "import socket\n"
        "sock = socket.socket()\n"
        "sock.settimeout(0.5)\n"
        "try:\n"
        "    sock.connect(('1.1.1.1', 80))\n"
        "except OSError as exc:\n"
        "    print(type(exc).__name__)\n"
        "else:\n"
        "    print('CONNECTED')\n"
    )

    result = manager.run(SandboxSpec(image=sandbox_image, command=["python", "-c", probe]))

    assert result.exit_code == 0
    assert result.timed_out is False
    assert result.stdout.strip() != ""
    assert result.stdout.strip() != "CONNECTED"


@pytest.mark.integration
def test_timeout_enforcement_and_container_cleanup(docker_client: Any, sandbox_image: str) -> None:
    manager = SandboxManager(client=docker_client)
    label = f"pytest-sandbox-{os.getpid()}"
    result = manager.run(
        SandboxSpec(
            image=sandbox_image,
            command=["python", "-c", "while True: pass"],
            # The manager must clamp this to the hard 3-second tool-call limit.
            timeout_seconds=30,
            labels={"orchestrator.test": label},
        )
    )

    assert result.timed_out is True
    assert result.exit_code == 124
    assert 2_000 <= result.duration_ms < 6_000
    assert TOOL_CALL_TIMEOUT_SECONDS == 3
    leftovers = docker_client.containers.list(
        all=True, filters={"label": f"orchestrator.test={label}"}
    )
    assert leftovers == []


@pytest.mark.integration
def test_fresh_sandbox_reward_verification_ignores_rollout_side_effects(
    docker_client: Any, sandbox_image: str, tmp_path: Path
) -> None:
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "solution.py").write_text("ANSWER = 0\n", encoding="utf-8")
    (baseline / "test_answer.py").write_text(
        "from solution import ANSWER\nassert ANSWER == 5\n", encoding="utf-8"
    )

    manager = SandboxManager(
        client=docker_client,
        repo_root=baseline,
        verification_image=sandbox_image,
    )
    # Simulate a rollout container that tampered with its own test file.
    tamper = (
        "import shutil\n"
        "shutil.copytree('/baseline', '/tmp/repo')\n"
        "open('/tmp/repo/test_answer.py', 'w').write('assert False')\n"
    )
    rollout = manager.run(
        SandboxSpec(
            image=sandbox_image,
            command=["python", "-c", tamper],
            volumes={str(baseline): {"bind": "/baseline", "mode": "ro"}},
        )
    )
    assert rollout.exit_code == 0

    patch = "--- a/solution.py\n+++ b/solution.py\n@@ -1 +1 @@\n-ANSWER = 0\n+ANSWER = 5\n"
    test_command = (
        'python -c "from pathlib import Path; '
        "from solution import ANSWER; "
        "assert ANSWER == 5; "
        "assert 'assert False' not in Path('test_answer.py').read_text(); "
        "print('PASS')\""
    )
    verification = manager.verify_in_fresh_sandbox(patch, test_command)

    assert verification.exit_code == 0
    assert verification.timed_out is False
    assert "PASS" in verification.stdout
    assert verification.container_id != rollout.container_id
    fresh_containers = docker_client.containers.list(
        all=True, filters={"label": "orchestrator.fresh_sandbox=true"}
    )
    assert fresh_containers == []
