"""Code executor tool — sandboxed code execution.

Allows the entity to run code snippets in a restricted environment.
Satisfies competence and curiosity drives.
"""

from __future__ import annotations

import asyncio
import io
import contextlib
import sys
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult


class CodeExecutorTool(BaseTool):
    """Run Python code in a restricted environment.

    Executes code in a sandboxed subprocess with timeout limits
    to prevent resource exhaustion.
    """

    # Preamble injected before user code to handle matplotlib and common setup
    _PREAMBLE = (
        "import os as _os; "
        "_os.environ.setdefault('MPLBACKEND', 'Agg'); "
    )

    def __init__(self, timeout: float = 30.0, max_output_size: int = 5000) -> None:
        self._timeout = timeout
        self._max_output_size = max_output_size

    @staticmethod
    def _interpreter() -> str:
        """The Python that runs the entity's code: this process's own.

        Resolved per call rather than cached at construction so a test (or an
        operator) can point it elsewhere by patching `sys.executable`, and so
        a frozen/embedded interpreter with an empty `sys.executable` still
        degrades to a name on PATH instead of trying to exec "".
        """
        return sys.executable or "python3"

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

        # Inject preamble for matplotlib Agg backend and other setup
        full_code = self._PREAMBLE + code

        try:
            # `sys.executable`, never a bare "python": Debian 12 ships no
            # `python` on PATH, so the bare name raised FileNotFoundError on
            # every execution attempt for a whole run — and the entity, unable
            # to see why, narrated "execution restrictions" for 200+ ticks
            # afterwards. The interpreter running the loop is the one
            # interpreter guaranteed to exist.
            process = await asyncio.create_subprocess_exec(
                self._interpreter(), "-c", full_code,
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
                # Extract the most useful error line from stderr
                error_msg = stderr_str or f"Process exited with code {process.returncode}"
                # Try to extract just the final exception line for clarity
                error_lines = [l for l in error_msg.strip().splitlines() if l.strip()]
                if error_lines:
                    last_line = error_lines[-1].strip()
                    # Show the last exception line plus context hint
                    if len(error_lines) > 1:
                        error_msg = f"{last_line} (see full traceback in output)"
                    else:
                        error_msg = last_line
                return ToolResult(
                    success=False,
                    output=stdout_str + ("\n" + stderr_str if stderr_str else ""),
                    error=error_msg,
                    metadata={"return_code": process.returncode},
                )

        except Exception as e:
            return ToolResult(success=False, error=f"Execution error: {str(e)}")
