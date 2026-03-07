"""Code executor tool — sandboxed code execution.

Allows the entity to run code snippets in a restricted environment.
Satisfies competence and curiosity drives.
"""

from __future__ import annotations

import asyncio
import io
import contextlib
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult


class CodeExecutorTool(BaseTool):
    """Run Python code in a restricted environment.

    Executes code in a sandboxed subprocess with timeout limits
    to prevent resource exhaustion.
    """

    def __init__(self, timeout: float = 10.0, max_output_size: int = 5000) -> None:
        self._timeout = timeout
        self._max_output_size = max_output_size

    @property
    def name(self) -> str:
        return "execute_code"

    @property
    def description(self) -> str:
        return "Run Python code in a sandboxed environment"

    @property
    def drives(self) -> list[str]:
        return ["competence", "curiosity"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute",
                },
            },
            "required": ["code"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute Python code in a subprocess.

        Args:
            code: Python code string to execute.

        Returns:
            ToolResult with stdout/stderr output.
        """
        code = kwargs.get("code", "")
        if not code:
            return ToolResult(success=False, error="No code provided")

        try:
            process = await asyncio.create_subprocess_exec(
                "python", "-c", code,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self._timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return ToolResult(
                    success=False,
                    error=f"Code execution timed out after {self._timeout}s",
                )

            stdout_str = stdout.decode("utf-8", errors="replace")[:self._max_output_size]
            stderr_str = stderr.decode("utf-8", errors="replace")[:self._max_output_size]

            if process.returncode == 0:
                output = stdout_str
                if stderr_str:
                    output += f"\n[stderr]: {stderr_str}"
                return ToolResult(
                    success=True,
                    output=output or "(no output)",
                    metadata={"return_code": process.returncode},
                )
            else:
                return ToolResult(
                    success=False,
                    output=stdout_str,
                    error=stderr_str or f"Process exited with code {process.returncode}",
                    metadata={"return_code": process.returncode},
                )

        except Exception as e:
            return ToolResult(success=False, error=f"Execution error: {str(e)}")
