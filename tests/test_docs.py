"""Tests that keep the documentation honest (Phase 6).

The phase's criterion is that "a technical reader who greps the code finds the
README accurate". Prose cannot be fully tested, but the parts that go stale
silently can be: paths that no longer exist, a provider or tool list that
drifted from the registry, an overclaim creeping back, and the observation
framework losing the taxonomy it exists to define.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from prometheus.llm import create_provider

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
OBSERVATIONS_DIR = REPO / "docs" / "observations"
OBSERVATIONS = OBSERVATIONS_DIR / "README.md"
DATA = OBSERVATIONS_DIR / "data"
PAPER = OBSERVATIONS_DIR / "2026-08-say-do-gap.md"
OPERATIONS = REPO / "docs" / "OPERATIONS.md"

# Papers are supplied by the operator, measured from real runs; nothing in
# docs/observations may be invented. A new paper must be added here
# deliberately, alongside its listing in the observations README.
OPERATOR_SUPPLIED_PAPERS = {
    "2026-08-say-do-gap.md",
}

# Paths the README names that are created at runtime, not committed.
RUNTIME_PATHS = {
    "logs/events.jsonl", "data/self_state.json", "data/goals.db", "data/STOP",
    "config.yaml", "data/semantic.db", "data/chroma",
    "logs/events-<UTC boot stamp>.jsonl",
}


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def observations() -> str:
    return OBSERVATIONS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def operations() -> str:
    return OPERATIONS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def paper() -> str:
    return PAPER.read_text(encoding="utf-8")


class TestRepoHygiene:
    """The one permitted deletion, and where the images went."""

    def test_project_spec_is_gone(self) -> None:
        """It was a byte-identical duplicate of the README."""
        assert not (REPO / "PROJECT_SPEC.md").exists()

    def test_no_stray_pngs_at_the_repo_root(self) -> None:
        assert list(REPO.glob("*.png")) == []

    def test_run_images_are_kept_and_referenced(self, readme: str) -> None:
        for name in (
            "drive_state_analysis.png",
            "tension_dance.png",
            "convergence_visualization.png",
        ):
            assert (REPO / "docs" / "images" / name).exists()
            assert name in readme


class TestReadmeAccuracy:
    """Claims in the README that the code can check."""

    def test_links_resolve(self, readme: str) -> None:
        for target in re.findall(r"\]\(([^)#][^)]*)\)", readme):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (REPO / target).exists(), f"README links to missing {target}"

    def test_status_table_paths_exist(self, readme: str) -> None:
        """Every path in the implementation-status table's 'Where' column."""
        rows = [
            line for line in readme.splitlines()
            if line.startswith("|") and line.count("|") >= 4
        ]
        assert rows, "the implementation-status table has gone missing"

        checked = 0
        for row in rows:
            where = row.rsplit("|", 2)[-2]
            for token in re.findall(r"`([^`]+)`", where):
                if token == "—" or token in RUNTIME_PATHS:
                    continue
                if not re.search(r"\.(py|md|yaml)$|/$", token):
                    continue
                candidates = [REPO / token, REPO / "prometheus" / token]
                assert any(c.exists() for c in candidates), (
                    f"status table cites missing path {token}"
                )
                checked += 1
        assert checked > 10, "the status table stopped citing code paths"

    def test_provider_list_matches_the_factory(self, readme: str) -> None:
        """The README lists exactly the providers the factory can build."""
        from prometheus.config import LLMConfig

        supported = set()
        for name in ("anthropic", "openai", "openrouter", "ollama", "vllm"):
            try:
                create_provider(LLMConfig(provider=name, model="m"))
            except Exception as exc:  # noqa: BLE001 — construction may need a key
                if "Unknown LLM provider" in str(exc):
                    continue
            supported.add(name)

        line = next(
            line for line in readme.splitlines()
            if "LLM providers" in line and "|" in line
        )
        for name in supported:
            assert name in line, f"README's provider list omits {name}"

    def test_tool_list_matches_the_registered_tools(self, readme: str) -> None:
        """Every tool the server registers is named in the README's table."""
        server_source = (REPO / "prometheus" / "api" / "server.py").read_text()
        registered = set(re.findall(r"tool_registry\.register\((\w+)\(", server_source))
        assert registered, "no tools are registered in _startup"

        tool_names = {
            "WebSearchTool": "web_search",
            "WebFetchTool": "web_fetch",
            "FileReadTool": "read_file",
            "FileWriteTool": "write_file",
            "CodeExecutorTool": "execute_code",
            "JournalTool": "journal",
            "APICallerTool": "api_call",
            "ShellTool": "shell",
        }
        line = next(
            line for line in readme.splitlines()
            if line.startswith("| Tools")
        )
        for cls in registered:
            name = tool_names.get(cls)
            assert name, f"unknown tool class {cls} — update this test"
            assert name in line, f"README's tool list omits {name}"

    def test_overclaims_are_gone(self, readme: str) -> None:
        """Phase 6 replaced the consciousness claims with honest language."""
        lowered = readme.lower()
        for phrase in (
            "not because we faked it",
            "none of this was programmed. it emerged.",
            "simulated consciousness",
        ):
            assert phrase not in lowered, f"overclaim is back: {phrase!r}"

        # The old system-prompt claim may be *quoted* once, in the passage
        # explaining that it was removed — never asserted again.
        if "genuine inner experience" in lowered:
            assert lowered.count("genuine inner experience") == 1
            assert "that claim is gone" in lowered

    def test_the_system_prompt_makes_no_such_claim(self) -> None:
        """The README's honesty claim has to be true of the live prompt."""
        from prometheus.llm.prompt_builder import CognitiveContext, PromptBuilder

        prompt = PromptBuilder().build_system_prompt(
            CognitiveContext(identity={"name": "Prometheus"}),
        ).lower()
        assert "genuine inner experience" not in prompt
        assert "conscious" not in prompt
        assert "autonomous digital entity" in prompt

    def test_dead_wiring_is_declared(self, readme: str) -> None:
        """Subsystems that exist but are not connected must say so."""
        assert "procedural.py" in readme
        assert "Not wired" in readme
        assert "base_tick_rate" in readme
        assert "Not built" in readme

    def test_the_four_signatures_are_the_frame(self, readme: str) -> None:
        for heading in (
            "Self-referential awareness",
            "Temporal continuity",
            "Valenced experience",
            "Intentionality",
        ):
            assert heading in readme

    def test_headline_kpi_is_named(self, readme: str) -> None:
        assert "forced-action rate" in readme.lower()
        assert "circuit_breaker_forced" in readme

    def test_no_uncommanded_cli_is_advertised(self, readme: str) -> None:
        """`prometheus install-tool` never existed; it must not be advertised."""
        commands = set(re.findall(r"prometheus ([a-z-]+)", readme))
        assert commands <= {"start", "analyze"}, (
            f"README advertises unimplemented commands: {commands - {'start', 'analyze'}}"
        )

    def test_the_log_rotation_claim_matches_the_default(self, readme: str) -> None:
        """The README says one log per boot; the config has to agree."""
        from prometheus.config import LoggingConfig

        assert LoggingConfig().rotate_per_boot is True
        section = readme.split("## Analysing a run", 1)[1].split("\n## ", 1)[0]
        assert "boot" in section.lower()
        assert "events-" in section, "the rotated filename shape is not shown"
        # …and the analyzer really does take more than one file.
        from prometheus.analysis import analyze_files, resolve_log_paths

        assert callable(analyze_files) and callable(resolve_log_paths)

    def test_the_status_table_covers_this_build_plans_work(self, readme: str) -> None:
        """Every Build Plan 2 phase left something the table has to name."""
        table = readme.split("## Implementation status", 1)[1].split("\n## ", 1)[0]
        for claim in (
            "core/directives.py",      # B — the directive channel
            "core/decision.py",        # C — honest feedback
            "core/execution.py",       # D — doing vs. describing
            "core/similarity.py",      # E — one Jaccard
            "memory/onnx_threads.py",  # F — quiet embeddings in containers
        ):
            assert claim in table, f"the status table omits {claim}"
        assert "one file per boot" in table.lower()


class TestObservationsFramework:
    """docs/observations/README.md is a specification, not a summary."""

    def test_papers_are_operator_supplied(self) -> None:
        """Nothing under docs/observations may be invented: only the spec
        README and the papers the operator supplied belong here."""
        assert OBSERVATIONS.exists()
        allowed = {"README.md"} | OPERATOR_SUPPLIED_PAPERS
        others = [
            p for p in OBSERVATIONS_DIR.iterdir()
            if p.is_file() and p.name not in allowed
        ]
        assert others == [], f"unexpected files under docs/observations: {others}"

    def test_every_supplied_paper_is_listed(self, observations: str) -> None:
        for name in OPERATOR_SUPPLIED_PAPERS:
            assert (OBSERVATIONS_DIR / name).exists()
            assert name in observations, f"observations index omits {name}"

    def test_paper_links_resolve(self, paper: str) -> None:
        for target in re.findall(r"\]\(([^)#][^)]*)\)", paper):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (PAPER.parent / target).exists(), (
                f"paper links to missing {target}"
            )

    def test_paper_cites_the_project_methodology(self, paper: str) -> None:
        """The paper must carry the framework's own evidence discipline."""
        assert "mechanism-verified" in paper
        assert "behavioral" in paper
        assert "version confound" in paper.lower()

    def test_the_archived_data_is_present(self) -> None:
        """The analyzer reports and the verification artifact the paper and
        README cite must be committed."""
        for name in (
            "baseline-001-analysis.txt",
            "run-002-analysis.txt",
            "run-002-full-analysis.txt",
            "run-004-analysis.txt",
            "run-004-artifact-hn-top20.csv",
        ):
            assert (DATA / name).exists(), f"missing archived data file {name}"

    def test_defines_the_epistemic_taxonomy(self, observations: str) -> None:
        for status in ("mechanism-verified", "behavioral", "artifact-corrected"):
            assert status in observations

    def test_behavioral_status_requires_parse_path_evidence(
        self, observations: str,
    ) -> None:
        assert "parse_path" in observations
        assert "structured" in observations
        assert "circuit_breaker_forced" in observations

    def test_defines_the_required_header(self, observations: str) -> None:
        for field in ("commit:", "run:", "findings:", "status:"):
            assert field in observations

    def test_flags_the_three_artifact_checks(self, observations: str) -> None:
        lowered = observations.lower()
        assert "version confound" in lowered
        assert "tick-rate coupling" in lowered
        assert "bucket boundaries" in lowered

    def test_names_the_five_runs(self, observations: str) -> None:
        assert re.search(r"runs?\s*\*?\*?2,\s*3,\s*4,\s*5\s*and\s*7", observations)

    def test_points_at_the_analysis_tool(self, observations: str) -> None:
        assert "prometheus analyze" in observations


class TestSetupPrerequisites:
    """The Tests section must name what a fresh clone needs before it is green."""

    def test_chroma_model_download_is_stated(self, readme: str) -> None:
        section = readme.split("## Tests", 1)[1].split("\n## ", 1)[0]
        assert "ChromaDB" in section
        assert "embedding model" in section

    def test_file_descriptor_limit_is_stated(self, readme: str) -> None:
        section = readme.split("## Tests", 1)[1].split("\n## ", 1)[0]
        assert "ulimit -n" in section
        assert "EMFILE" in section


class TestOperationsDoc:
    """OPERATIONS.md is the operator's contract; the code must match it."""

    def test_documents_the_bind_address_default(self, operations: str) -> None:
        from prometheus.config import ServerConfig

        assert ServerConfig().host in operations
        assert "server.host" in operations
        assert "--host" in operations

    def test_says_the_api_is_unauthenticated(self, operations: str) -> None:
        lowered = operations.lower()
        assert "no authentication" in lowered or "unauthenticated" in lowered
        # The endpoints that make exposure matter are named, not hand-waved.
        for endpoint in ("/api/chat", "/api/config"):
            assert endpoint in operations

    def test_documents_the_duplicate_goal_guard(self, operations: str) -> None:
        from prometheus.config import GoalsConfig

        assert "goals.duplicate_similarity_threshold" in operations
        assert str(GoalsConfig().duplicate_similarity_threshold) in operations
        assert "goal.spawn_suppressed" in operations

    def test_documents_chat_as_a_goal_creation_surface(self, operations: str) -> None:
        """The directive channel changes who can set the entity's agenda.

        An operator who reads OPERATIONS.md and configures everything it names
        must not be surprised to find that `POST /api/chat` now creates goals,
        or that review mode does not gate them by default.
        """
        assert "directives.require_review" in operations
        assert "directives.enabled" in operations
        assert "user_directive" in operations
        assert "directive.detected" in operations
        # The review-mode hole is stated where review mode is discussed.
        assert "exempt" in operations.lower()

    def test_documents_per_boot_log_rotation(self, operations: str) -> None:
        """Rotation moves the file the operator's tooling watches."""
        assert "logging.rotate_per_boot" in operations
        assert "events-" in operations
        # Anything that stats a fixed filename has to be told to follow the
        # newest one instead — including the watchdog this document ships.
        section = operations.split("## 6.", 1)[1].split("\n## ", 1)[0]
        script = section.split("```bash", 1)[1].split("```", 1)[0]
        assert "events*.jsonl" in script
        assert "logs/events.jsonl" not in script, (
            "the watchdog still stats a filename rotation no longer writes"
        )
        # The upgrade hazard is stated in prose, since a watchdog left pointing
        # at the old path will stop a healthy entity.
        assert "logs/events.jsonl" in section

    def test_documents_the_onnx_workaround(self, operations: str) -> None:
        """Phase F's other half: what the process does, and what the operator
        does if it is not enough."""
        from prometheus.config import MemoryConfig

        assert "memory.onnx_intra_op_threads" in operations
        assert str(MemoryConfig().onnx_intra_op_threads) in operations
        assert "onnxruntime" in operations
        assert "pthread_setaffinity_np" in operations
        # A workaround the operator can apply outside the repo, per the phase.
        assert "cpuset" in operations or "taskset" in operations
