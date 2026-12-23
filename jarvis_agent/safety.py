"""Sandboxing and command interception.

IMPORTANT — read this before trusting anything here:

    The AST guard below is a *filter*, not a *jail*. Static analysis of source
    can be circumvented by a sufficiently capable model or adversary (obfuscated
    imports, getattr chains, bytecode tricks). Treat it as defense-in-depth.

    The real security boundary is process/OS isolation. For genuinely dynamic
    code, run it in the hardened Docker sandbox (``DockerSandbox``) with no
    network, a read-only root filesystem, a non-root user, and CPU/memory caps.
    Never ``exec()`` untrusted code in this process — this module refuses to.

For the schedule/task MVP there is no arbitrary code execution in the hot path:
the agent can only call the registered structured tools. This module exists for
the case where a future skill needs to run generated code, and to satisfy the
"intercept unauthorized path access" requirement.
"""

from __future__ import annotations

import ast
import asyncio
import logging
from dataclasses import dataclass

from jarvis_agent.config import Settings
from jarvis_agent.errors import SafetyViolationError

log = logging.getLogger("jarvis.safety")

# Modules that grant local system / network / process access.
_FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "importlib",
        "ctypes",
        "multiprocessing",
        "resource",
        "pty",
        "signal",
        "requests",
        "urllib",
        "http",
    }
)

# Builtins that enable escape or dynamic execution.
_FORBIDDEN_NAMES = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "globals", "getattr", "setattr"}
)

# Attribute accesses that leak environment / dunder internals.
_FORBIDDEN_ATTRS = frozenset(
    {"environ", "__globals__", "__builtins__", "__subclasses__", "__bases__", "__mro__"}
)

# Literal path fragments that must never appear.
_FORBIDDEN_PATH_FRAGMENTS = ("/etc", "/root", "/proc", "/sys", "~/.ssh", "/.aws")


@dataclass
class SafetyReport:
    ok: bool
    violations: list[str]


class StaticCodeGuard:
    """AST-based rejection of dangerous constructs. Fails closed on parse errors."""

    def analyze(self, code: str) -> SafetyReport:
        violations: list[str] = []

        for frag in _FORBIDDEN_PATH_FRAGMENTS:
            if frag in code:
                violations.append(f"forbidden path reference: {frag}")

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return SafetyReport(ok=False, violations=[f"unparseable code: {exc.msg}"])

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _FORBIDDEN_MODULES:
                        violations.append(f"forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    violations.append(f"forbidden import-from: {node.module}")
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
                violations.append(f"forbidden builtin: {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
                violations.append(f"forbidden attribute: .{node.attr}")

        return SafetyReport(ok=not violations, violations=violations)


class DockerSandbox:
    """Runs code in a locked-down container. This is the actual boundary.

    Hardening flags:
      --network none          no egress
      --read-only             read-only root filesystem
      --user 65534:65534      run as nobody
      --cap-drop ALL          drop all Linux capabilities
      --pids-limit / --memory / --cpus   resource caps
      --tmpfs /tmp            writable scratch only
    """

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    async def run(self, code: str) -> dict:
        args = [
            "docker", "run", "--rm", "-i",
            "--network", "none",
            "--read-only",
            "--user", "65534:65534",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", "64",
            "--memory", self._s.sandbox_mem_limit,
            "--cpus", self._s.sandbox_cpus,
            "--tmpfs", "/tmp:rw,size=16m",
            self._s.sandbox_docker_image,
            "python", "-I", "-c", code,
        ]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(), timeout=self._s.sandbox_wall_timeout_s
            )
        except asyncio.TimeoutError:
            proc.kill()
            raise SafetyViolationError("sandbox execution timed out")
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": out.decode(errors="replace")[:8000],
            "stderr": err.decode(errors="replace")[:8000],
        }


class SafeExecutor:
    """Front door for any dynamic code execution the agent might request."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._guard = StaticCodeGuard()
        self._docker = DockerSandbox(settings) if settings.sandbox_docker_enabled else None

    async def execute(self, code: str) -> dict:
        report = self._guard.analyze(code)
        if not report.ok:
            log.warning('{"lvl":"WARN","evt":"safety_block","violations":%s}', report.violations)
            raise SafetyViolationError(
                "code rejected by static guard", violations=report.violations
            )
        if self._docker is None:
            # Fail closed: we never exec unverified code in-process.
            raise SafetyViolationError(
                "dynamic execution disabled: enable the Docker sandbox to run code"
            )
        return await self._docker.run(code)
