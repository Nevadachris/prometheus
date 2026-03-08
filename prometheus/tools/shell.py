"""Shell tool — SSH access to the entity's personal VM.

Gives the entity a persistent workspace where it can build projects,
run experiments, install packages, and have real computational autonomy.
Satisfies competence, autonomy, novelty, and expression drives.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shlex
import uuid
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


def _is_complex_command(command: str) -> bool:
    """Detect commands that will have quoting issues through SSH + bash -c.

    Complex commands include inline Python scripts, heredocs, commands
    with many nested quotes, and multi-line commands.  Simple commands
    (ls, mkdir, cat, git, etc.) go through the fast direct path.
    """
    return (
        "python3 -c" in command
        or "python -c" in command
        or "\n" in command
        or command.count("'") > 2
        or command.count('"') > 4
        or "cat <<" in command  # heredoc
        or "cat >" in command  # file write with content
    )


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

        Simple commands run directly through SSH. Complex commands
        (multi-line, inline Python, heavy quoting) are base64-encoded
        and written to a temp file on the VM first, completely avoiding
        nested quoting issues.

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
            if _is_complex_command(command):
                return await self._execute_via_tempfile(command)
            else:
                return await self._execute_direct(command)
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

    # ── Direct execution (simple commands) ─────────────────────────────

    async def _execute_direct(self, command: str) -> ToolResult:
        """Execute a simple command directly through SSH + bash -c."""
        full_command = f"cd /home/{self._ssh_user} && {command}"

        stdout_str, stderr_str, returncode = await self._run_ssh(
            "bash", "-c", shlex.quote(full_command),
        )
        return self._build_result(command, stdout_str, stderr_str, returncode)

    # ── Tempfile execution (complex commands) ──────────────────────────

    async def _execute_via_tempfile(self, command: str) -> ToolResult:
        """Execute a complex command by writing it to a temp file on the VM.

        Base64-encodes the command to completely avoid nested quoting.
        The encoded payload is safe inside single quotes because base64
        only contains [A-Za-z0-9+/=].
        """
        full_command = f"cd /home/{self._ssh_user} && {command}"
        encoded = base64.b64encode(full_command.encode()).decode()
        temp_file = f"/tmp/prometheus_cmd_{uuid.uuid4().hex[:8]}.sh"

        # Write the script to a temp file via base64 decode
        setup_cmd = f"echo '{encoded}' | base64 -d > {temp_file} && chmod +x {temp_file}"
        setup_out, setup_err, setup_rc = await self._run_ssh(setup_cmd)
        if setup_rc != 0:
            return ToolResult(
                success=False,
                error=f"Failed to write temp script: {setup_err}",
                metadata={"command": command[:200], "return_code": setup_rc},
            )

        # Execute the temp file
        stdout_str, stderr_str, returncode = await self._run_ssh(f"bash {temp_file}")

        # Clean up (fire-and-forget, don't let cleanup failure affect result)
        try:
            await self._run_ssh(f"rm -f {temp_file}")
        except Exception:
            pass

        return self._build_result(command, stdout_str, stderr_str, returncode)

    # ── SSH transport ──────────────────────────────────────────────────

    async def _run_ssh(self, *args: str) -> tuple[str, str, int]:
        """Run a command over SSH and return (stdout, stderr, returncode).

        Args:
            *args: Command and arguments to pass after the ssh connection
                   string.  For direct execution this is typically
                   ("bash", "-c", quoted_cmd).  For tempfile execution
                   this is a single shell string.

        Returns:
            Tuple of (stdout, stderr, returncode).
        """
        proc = await asyncio.create_subprocess_exec(
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout=10",
            "-p", str(self._ssh_port),
            "-i", self._ssh_key_path,
            f"{self._ssh_user}@{self._ssh_host}",
            *args,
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
            raise asyncio.TimeoutError(f"Command timed out after {self._timeout}s")

        stdout_str = stdout.decode("utf-8", errors="replace")[:self._max_output_chars]
        stderr_str = stderr.decode("utf-8", errors="replace")[:self._max_output_chars]

        return stdout_str, stderr_str, proc.returncode

    # ── Result building ────────────────────────────────────────────────

    def _build_result(
        self,
        command: str,
        stdout_str: str,
        stderr_str: str,
        returncode: int,
    ) -> ToolResult:
        """Build a ToolResult from SSH command output."""
        if returncode == 0:
            output = stdout_str
            if stderr_str:
                output += f"\n[stderr]: {stderr_str}"
            logger.info(f"Shell command succeeded: {command[:80]}")
            return ToolResult(
                success=True,
                output=output or "(no output)",
                metadata={
                    "command": command[:200],
                    "return_code": returncode,
                },
            )
        else:
            error_msg = stderr_str or f"Command exited with code {returncode}"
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
                    "return_code": returncode,
                },
            )
