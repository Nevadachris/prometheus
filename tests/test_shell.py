"""Tests for the shell tool — SSH execution, quoting, and complexity detection."""

import pytest

from prometheus.tools.shell import ShellTool, _is_complex_command


# ── Complexity Detection Tests ──────────────────────────────────────────────


class TestComplexityDetection:
    """Tests for _is_complex_command."""

    def test_simple_ls(self) -> None:
        assert not _is_complex_command("ls ~/projects")

    def test_simple_mkdir(self) -> None:
        assert not _is_complex_command("mkdir -p ~/projects/foo")

    def test_simple_git(self) -> None:
        assert not _is_complex_command("git clone https://github.com/user/repo.git")

    def test_simple_chained(self) -> None:
        assert not _is_complex_command("cd ~/projects && ls -la")

    def test_complex_python_c(self) -> None:
        assert _is_complex_command("python3 -c \"print('hello')\"")

    def test_complex_python_c_single(self) -> None:
        assert _is_complex_command("python -c 'import json; print(json.dumps({\"a\": 1}))'")

    def test_complex_multiline(self) -> None:
        assert _is_complex_command("echo line1\necho line2")

    def test_complex_many_single_quotes(self) -> None:
        assert _is_complex_command("echo 'a' 'b' 'c'")

    def test_complex_many_double_quotes(self) -> None:
        assert _is_complex_command('echo "a" "b" "c" "d" "e"')

    def test_complex_heredoc(self) -> None:
        assert _is_complex_command("cat << 'EOF'\nhello\nEOF")

    def test_complex_cat_redirect(self) -> None:
        assert _is_complex_command("cat > file.py << 'EOF'")

    def test_complex_python_urllib(self) -> None:
        cmd = (
            "python3 -c \"import urllib.request, json; "
            "data = json.loads(urllib.request.urlopen("
            "'https://api.example.com').read()); "
            "print(data['title'])\""
        )
        assert _is_complex_command(cmd)


# ── ShellTool Unit Tests ───────────────────────────────────────────────────


class TestShellTool:
    """Tests for ShellTool without a real SSH connection."""

    @pytest.fixture
    def tool(self) -> ShellTool:
        return ShellTool(ssh_host="", ssh_user="prometheus")

    @pytest.mark.asyncio
    async def test_no_command(self, tool: ShellTool) -> None:
        result = await tool.execute()
        assert not result.success
        assert "No command" in result.error

    @pytest.mark.asyncio
    async def test_no_host(self, tool: ShellTool) -> None:
        result = await tool.execute(command="ls")
        assert not result.success
        assert "VM not configured" in result.error

    def test_metadata(self, tool: ShellTool) -> None:
        assert tool.name == "shell"
        assert "competence" in tool.drives
        assert "autonomy" in tool.drives

    def test_parameters(self, tool: ShellTool) -> None:
        params = tool.parameters
        assert "command" in params["properties"]
        assert "command" in params["required"]


# ── Base64 Encoding Roundtrip ──────────────────────────────────────────────


class TestBase64Roundtrip:
    """Verify that the base64 approach preserves complex commands."""

    def test_python_script_with_quotes(self) -> None:
        import base64
        cmd = (
            "python3 -c \"import urllib.request, json; "
            "data = json.loads(urllib.request.urlopen("
            "'https://api.example.com', headers={'User-Agent': 'Test/1.0'}).read()); "
            "print(data['title'])\""
        )
        encoded = base64.b64encode(cmd.encode()).decode()
        decoded = base64.b64decode(encoded).decode()
        assert decoded == cmd

    def test_multiline_script(self) -> None:
        import base64
        cmd = "#!/bin/bash\nfor i in 1 2 3; do\n  echo \"item $i\"\ndone"
        encoded = base64.b64encode(cmd.encode()).decode()
        decoded = base64.b64decode(encoded).decode()
        assert decoded == cmd

    def test_base64_has_no_shell_special_chars(self) -> None:
        import base64
        cmd = "python3 -c \"print('hello \\\"world\\\"')\""
        encoded = base64.b64encode(cmd.encode()).decode()
        # base64 only contains [A-Za-z0-9+/=]
        safe_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
        assert all(c in safe_chars for c in encoded)
