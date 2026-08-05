"""Tests that keep the documentation honest (Phase 6, revised at publish).

The phase's criterion is that "a technical reader who greps the code finds the
README accurate". Prose cannot be fully tested, but the parts that go stale
silently can be: paths that no longer exist, counts that drifted from the
registries, an overclaim creeping back, and the observation framework losing
the taxonomy it exists to define. The publish pass replaced the README with
the public-facing version; these tests pin the claims that README actually
makes. The banned-overclaims list may grow but never shrink.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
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
IMAGES = REPO / "docs" / "images"

# Assets the README references that the operator drops in just before the
# repository goes public. Remove an entry once the file is committed; the
# link check enforces existence for everything not listed here.
PENDING_OPERATOR_ASSETS = {
    "docs/images/observer-directive.png",
}

# Papers are supplied by the operator, measured from real runs; nothing in
# docs/observations may be invented. A new paper must be added here
# deliberately, alongside its listing in the observations README.
OPERATOR_SUPPLIED_PAPERS = {
    "2026-08-say-do-gap.md",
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
    """What may not ship at the repo root, and where the run data went."""

    def test_project_spec_is_gone(self) -> None:
        """It was a byte-identical duplicate of the README."""
        assert not (REPO / "PROJECT_SPEC.md").exists()

    def test_no_stray_pngs_at_the_repo_root(self) -> None:
        assert list(REPO.glob("*.png")) == []

    def test_no_raw_memory_stores(self) -> None:
        """Chroma binaries and self-state snapshots are run data, not source."""
        assert list(REPO.glob("data.bak-*")) == []

    def test_no_run_artifacts_at_the_repo_root(self) -> None:
        """Analysis reports and verification artifacts live under
        docs/observations/data/, not at the root."""
        assert list(REPO.glob("*-analysis.txt")) == []
        assert list(REPO.glob("*.csv")) == []
        assert list(REPO.glob("*.jsonl")) == []

    def test_stale_illustrations_are_gone(self) -> None:
        """The three v1-era plots predated the current architecture; two were
        drawn sinusoids, not measurements. Nothing references them."""
        for name in (
            "drive_state_analysis.png",
            "tension_dance.png",
            "convergence_visualization.png",
        ):
            assert not (IMAGES / name).exists()

    def test_every_committed_image_is_referenced(self, readme: str) -> None:
        """docs/images may not accumulate images the README doesn't show."""
        if not IMAGES.exists():
            return
        for image in IMAGES.iterdir():
            if image.is_file():
                assert image.name in readme, f"unreferenced image {image.name}"


class TestReadmeAccuracy:
    """Claims in the README that the code can check."""

    def test_links_resolve(self, readme: str) -> None:
        for target in re.findall(r"\]\(([^)#][^)]*)\)", readme):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target in PENDING_OPERATOR_ASSETS:
                continue
            assert (REPO / target).exists(), f"README links to missing {target}"

    def test_the_test_count_badge_is_not_inflated(self, readme: str) -> None:
        """The badge says how many tests there are; collection must agree.

        Asserted as >= so the badge doesn't rot with every added test — it
        may only understate, never overstate.
        """
        badge = re.search(r"badge/tests-(\d+)-", readme)
        assert badge, "the tests badge has gone missing"
        claimed = int(badge.group(1))
        # The prose count must agree with the badge.
        assert f"{claimed:,}" in readme

        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q",
             str(REPO / "tests")],
            capture_output=True, text=True, cwd=REPO, timeout=600,
        )
        collected = re.search(r"(\d+) tests collected", result.stdout)
        assert collected, f"could not count tests: {result.stdout[-500:]}"
        assert int(collected.group(1)) >= claimed, (
            f"badge claims {claimed} tests but only "
            f"{collected.group(1)} collect"
        )

    def test_the_recommended_provider_is_buildable(self, readme: str) -> None:
        """The README recommends vLLM and requires two resolvable endpoints."""
        from prometheus.config import LLMConfig

        assert "vLLM" in readme
        try:
            create_provider(LLMConfig(provider="vllm", model="m"))
        except Exception as exc:  # noqa: BLE001 — construction may need a key
            assert "Unknown LLM provider" not in str(exc)

        # "Two LLM endpoints ... resolved independently" is a config claim.
        assert callable(LLMConfig(provider="vllm", model="m").resolve_primary)
        assert callable(LLMConfig(provider="vllm", model="m").resolve_background)

    def test_the_tool_count_matches_the_registry(self, readme: str) -> None:
        """The architecture diagram counts the tools every deployment gets.

        Shell is registered only when `vm.enabled` is set, so it is not in
        the count; the AST walk keeps this from silently drifting when a
        tool is added or made conditional.
        """
        source = (REPO / "prometheus" / "api" / "server.py").read_text()
        tree = ast.parse(source)
        registrations = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "tool_registry"
        ]
        assert registrations, "no tools are registered in _startup"
        conditional_ids = {
            id(node)
            for branch in ast.walk(tree) if isinstance(branch, ast.If)
            for node in ast.walk(branch) if isinstance(node, ast.Call)
        }
        unconditional = [r for r in registrations if id(r) not in conditional_ids]

        claim = re.search(r"(\d+) tools", readme)
        assert claim, "the README no longer counts its tools"
        assert int(claim.group(1)) == len(unconditional), (
            f"README claims {claim.group(1)} tools; "
            f"{len(unconditional)} register unconditionally"
        )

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

    def test_headline_kpi_is_named(self, readme: str) -> None:
        assert "forced-action rate" in readme.lower()
        assert "parse_path" in readme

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
        assert "rotated per boot" in readme
        assert "events-" in readme, "the rotated filename shape is not shown"
        # …and the analyzer really does take more than one file.
        from prometheus.analysis import analyze_files, resolve_log_paths

        assert callable(analyze_files) and callable(resolve_log_paths)

    def test_repository_map_paths_exist(self, readme: str) -> None:
        """Every path the repository map names must exist."""
        section = readme.split("## Repository map", 1)[1]
        block = section.split("```", 2)[1]
        checked = 0
        for line in block.splitlines():
            tokens = line.split()
            if not tokens:
                continue
            token = tokens[0]
            if not re.fullmatch(r"[\w./-]+(/|\.py)", token):
                continue
            assert (REPO / token).exists(), f"repository map cites missing {token}"
            checked += 1
        assert checked >= 8, "the repository map stopped citing paths"

    def test_the_status_table_stays_honest(self, readme: str) -> None:
        """The Honest status table's admissions are load-bearing: the known
        open issue stays declared until a phase actually fixes it, and the
        subsystems the table claims exist must map to files."""
        table = readme.split("## Honest status", 1)[1].split("\n## ", 1)[0]
        assert "Known open issues" in table
        assert "execute_code" in table and "cwd" in table, (
            "the executor-cwd issue is no longer declared — if it was fixed, "
            "update the table and this test together"
        )
        for path in (
            "prometheus/core/directives.py",   # directive channel
            "prometheus/core/execution.py",    # doing-vs-describing gate
            "prometheus/core/safety.py",       # rate limiter, kill file
            "prometheus/core/goals.py",        # goal layer
            "prometheus/analysis.py",          # the statistics engine
        ):
            assert (REPO / path).exists(), f"status table subsystem lost {path}"

    def test_run_metrics_match_the_archived_reports(self, readme: str) -> None:
        """Every number in the measured-runs table must appear in the
        analyzer report it cites — the README may not drift from the data."""
        expectations = {
            "baseline-001-analysis.txt": ("1.30%", "74.0", "66.2%"),
            "run-002-analysis.txt": ("0.84%", "82.4", "78.1%"),
            "run-004-analysis.txt": ("8.33%", "66.7", "83.3%", "user_directive"),
        }
        for filename, numbers in expectations.items():
            report = (DATA / filename).read_text(encoding="utf-8")
            for number in numbers:
                assert number in readme, f"README dropped {number} ({filename})"
                assert number in report, (
                    f"README quotes {number} but {filename} does not contain it"
                )

    def test_the_finding_paper_is_linked(self, readme: str) -> None:
        """The say–do-gap paper is the README's central citation."""
        assert "docs/observations/2026-08-say-do-gap.md" in readme
        assert PAPER.exists()


class TestObservationsFramework:
    """docs/observations/README.md is a specification, not a summary."""

    def test_papers_are_operator_supplied(self) -> None:
        """Nothing under docs/observations may be invented: only the spec
        README and the papers the operator supplied belong here."""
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


class TestSetupPrerequisites:
    """The Tests section must name what a fresh clone needs before it is green."""

    def test_chroma_model_download_is_stated(self, readme: str) -> None:
        section = readme.split("## Tests", 1)[1].split("\n## ", 1)[0]
        assert "ChromaDB" in section
        assert "embedding model" in section

    def test_file_descriptor_limit_is_stated(self, readme: str) -> None:
        section = readme.split("## Tests", 1)[1].split("\n## ", 1)[0]
        assert "ulimit -n" in section
        assert "vector-store handles" in section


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
