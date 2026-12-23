"""Static safety guard tests — pure, no external deps."""

from __future__ import annotations

import pytest

from jarvis_agent.config import Settings
from jarvis_agent.errors import SafetyViolationError
from jarvis_agent.safety import SafeExecutor, StaticCodeGuard


@pytest.mark.parametrize(
    "code",
    [
        "import os\nprint(os.environ)",
        "from subprocess import run",
        "open('/etc/passwd').read()",
        "__import__('socket')",
        "x = ().__class__.__bases__",
        "data = eval('1+1')",
    ],
)
def test_guard_blocks_dangerous(code: str) -> None:
    report = StaticCodeGuard().analyze(code)
    assert report.ok is False
    assert report.violations


@pytest.mark.parametrize(
    "code",
    [
        "total = sum([1, 2, 3])",
        "def add(a, b):\n    return a + b\nadd(2, 3)",
        "nums = [n * 2 for n in range(5)]",
    ],
)
def test_guard_allows_benign(code: str) -> None:
    assert StaticCodeGuard().analyze(code).ok is True


@pytest.mark.asyncio
async def test_executor_refuses_when_docker_disabled() -> None:
    ex = SafeExecutor(Settings(sandbox_docker_enabled=False))
    with pytest.raises(SafetyViolationError):
        await ex.execute("print('hello')")  # safe code, but no jail available


@pytest.mark.asyncio
async def test_executor_blocks_before_docker() -> None:
    ex = SafeExecutor(Settings(sandbox_docker_enabled=True))
    with pytest.raises(SafetyViolationError):
        await ex.execute("import os")  # rejected by static guard, never reaches docker
