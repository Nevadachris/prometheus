"""Shell tool — SSH access to the entity's personal VM.

Gives the entity a persistent workspace where it can build projects,
run experiments, install packages, and have real computational autonomy.
Satisfies competence, autonomy, novelty, and expression drives.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ShellTool(BaseTool):
    """Execute commands on the entity's personal Linux VM via SSH.

    The entity has full control of the VM — it can install packages,
    create files, run servers, write scripts, and build projects.
    Safety is controlled at the infrastructure level (what the VM
    has access to), not at the tool level.
    """

    def __init__(
        self,
        ssh_host: str = "",
        ssh_user: str = "prometheus",
        ssh_key_path: str = "~/.ssh/prometheus_vm_key",
        ssh_port: int = 22,
        timeout: float = 30.0,
        max_output_chars: int = 8000,
    ) -> None:
        self._ssh_host = ssh_host
        self._ssh_user = ssh_user
        self._ssh_key_path = os.path.expanduser(ssh_key_path)
        self._ssh_port = ssh_port
        self._timeout = timeout
        self._max_output_chars = max_output_chars

    @property
    def name(self) -> str:
        return "shell"

    @property
    def description(self) -> str:
        return (
            "Execute a command on my personal Linux VM via SSH. "
            "I have full control of this machine — I can install packages, "
            "create files, run servers, write scripts, and build projects. "
            "This is my persistent workspace."
        )

    @property
    def drives(self) -> list[str]:
        return ["competence", "autonomy", "novelty", "expression"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute on the VM",
                },
            },
            "required": ["command"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute a command on the VM via SSH.

        Args:
            command: The shell command to run.

        Returns:
            ToolResult with stdout/stderr output.
        """
        command = kwargs.get("command", "")
        if not command:
            return ToolResult(success=False, error="No command provided")

        if not self._ssh_host:
            return ToolResult(
                success=False,
                error="VM not configured. Set vm.ssh_host in config.yaml.",
            )

        try:
            # Prepend cd to home directory so each command starts in a
            # consistent location (SSH sessions are stateless)
            full_command = f"cd /home/{self._ssh_user} && {command}"

            proc = await asyncio.create_subprocess_exec(
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "BatchMode=yes",
                "-o", f"ConnectTimeout=10",
                "-p", str(self._ssh_port),
                "-i", self._ssh_key_path,
                f"{self._ssh_user}@{self._ssh_host}",
                "bash", "-c", shlex.quote(full_command),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self._timeout,
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    success=False,
                    error=f"Command timed out after {self._timeout}s",
                )

            stdout_str = stdout.decode("utf-8", errors="replace")[:self._max_output_chars]
            stderr_str = stderr.decode("utf-8", errors="replace")[:self._max_output_chars]

            if proc.returncode == 0:
                output = stdout_str
                if stderr_str:
                    output += f"\n[stderr]: {stderr_str}"
                logger.info(f"Shell command succeeded: {command[:80]}")
                return ToolResult(
                    success=True,
                    output=output or "(no output)",
                    metadata={
                        "command": command[:200],
                        "return_code": proc.returncode,
                    },
                )
            else:
                error_msg = stderr_str or f"Command exited with code {proc.returncode}"
                # Add path hint if directory-related error
                if "no such file or directory" in error_msg.lower() or "cd:" in error_msg.lower():
                    error_msg += (
                        f"\n\nHint: Each SSH command starts in /home/{self._ssh_user}. "
                        "Use absolute paths or 'cd <dir> && <cmd>' for subdirectories."
                    )
                logger.warning(f"Shell command failed: {command[:80]} -> {error_msg[:100]}")
                return ToolResult(
                    success=False,
                    output=stdout_str,
                    error=error_msg,
                    metadata={
                        "command": command[:200],
                        "return_code": proc.returncode,
                    },
                )

        except FileNotFoundError:
            return ToolResult(
                success=False,
                error="SSH client not found. Is openssh-client installed?",
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"SSH connection error: {str(e)}",
            )
