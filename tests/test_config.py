"""Tests for configuration loading and environment variable interpolation."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from prometheus.config import (
    PrometheusConfig,
    LLMConfig,
    DrivesConfig,
    DriveConfig,
    EmotionConfig,
    MemoryConfig,
    ConsciousnessConfig,
    IdentityConfig,
    PersistenceConfig,
    ServerConfig,
    LoggingConfig,
    load_config,
    _interpolate_env_vars,
)


class TestEnvInterpolation:
    """Tests for environment variable interpolation."""

    def test_interpolate_simple_string(self) -> None:
        os.environ["TEST_KEY"] = "test_value"
        result = _interpolate_env_vars("${TEST_KEY}")
        assert result == "test_value"
        del os.environ["TEST_KEY"]

    def test_interpolate_in_string(self) -> None:
        os.environ["TEST_API_KEY"] = "sk-12345"
        result = _interpolate_env_vars("Bearer ${TEST_API_KEY}")
        assert result == "Bearer sk-12345"
        del os.environ["TEST_API_KEY"]

    def test_interpolate_missing_env_var_returns_empty(self) -> None:
        result = _interpolate_env_vars("${NONEXISTENT_VAR_12345}")
        assert result == ""

    def test_interpolate_dict(self) -> None:
        os.environ["TEST_VAL"] = "hello"
        result = _interpolate_env_vars({"key": "${TEST_VAL}", "other": "static"})
        assert result == {"key": "hello", "other": "static"}
        del os.environ["TEST_VAL"]

    def test_interpolate_list(self) -> None:
        os.environ["TEST_ITEM"] = "item1"
        result = _interpolate_env_vars(["${TEST_ITEM}", "static"])
        assert result == ["item1", "static"]
        del os.environ["TEST_ITEM"]

    def test_interpolate_nested(self) -> None:
        os.environ["TEST_NESTED"] = "deep_value"
        result = _interpolate_env_vars({"level1": {"level2": "${TEST_NESTED}"}})
        assert result == {"level1": {"level2": "deep_value"}}
        del os.environ["TEST_NESTED"]

    def test_interpolate_non_string(self) -> None:
        assert _interpolate_env_vars(42) == 42
        assert _interpolate_env_vars(3.14) == 3.14
        assert _interpolate_env_vars(True) is True
        assert _interpolate_env_vars(None) is None

    def test_no_interpolation_needed(self) -> None:
        assert _interpolate_env_vars("plain string") == "plain string"

    def test_multiple_vars_in_string(self) -> None:
        os.environ["TEST_A"] = "hello"
        os.environ["TEST_B"] = "world"
        result = _interpolate_env_vars("${TEST_A} ${TEST_B}")
        assert result == "hello world"
        del os.environ["TEST_A"]
        del os.environ["TEST_B"]


class TestDefaultConfig:
    """Tests for default configuration values."""

    def test_default_llm_config(self) -> None:
        config = LLMConfig()
        assert config.provider == "anthropic"
        assert config.model == "claude-opus-4-20250514"
        assert config.temperature == 0.8
        assert config.max_tokens == 4096
        assert config.timeout == 30.0

    def test_default_drive_config(self) -> None:
        # The rates are the Phase E retune (finding F7); the rebuild times they
        # imply are asserted in tests/test_memory_identity_hygiene.py.
        config = DrivesConfig()
        assert config.curiosity.initial_value == 0.3
        assert config.curiosity.decay_rate == 0.003
        assert config.curiosity.threshold == 0.7
        assert config.rest.initial_value == 0.0
        assert config.rest.decay_rate == 0.0008
        assert config.thinking_curiosity_fraction == 0.3

    def test_default_emotion_config(self) -> None:
        config = EmotionConfig()
        assert config.baseline_valence == 0.1
        assert config.baseline_arousal == 0.3
        assert config.baseline_dominance == 0.5
        assert config.decay_rate == 0.05

    def test_default_memory_config(self) -> None:
        config = MemoryConfig()
        assert config.working_memory_capacity == 10
        assert config.importance_threshold == 0.3

    def test_default_consciousness_config(self) -> None:
        config = ConsciousnessConfig()
        assert config.base_tick_rate == 5.0
        assert config.min_tick_rate == 1.0
        assert config.max_tick_rate == 30.0

    def test_default_identity_config(self) -> None:
        config = IdentityConfig()
        assert config.name == "Prometheus"
        assert config.openness == 0.8
        assert config.neuroticism == 0.3

    def test_default_server_config(self) -> None:
        config = ServerConfig()
        # Loopback by default: the API is unauthenticated, so a reachable bind
        # hands chat, goal approve/reject and POST /config to whoever can route
        # to the port. Exposure must be an operator's explicit decision.
        assert config.host == "127.0.0.1"
        assert config.port == 8000

    def test_server_host_is_overridable(self) -> None:
        """The default is loopback; binding an interface stays possible."""
        assert ServerConfig(host="100.64.0.7").host == "100.64.0.7"

    def test_default_persistence_config(self) -> None:
        config = PersistenceConfig()
        assert config.enabled is True
        assert config.path == "data/self_state.json"
        assert config.snapshot_interval_ticks == 12
        assert config.snapshot_before_risky_ops is True
        assert config.fresh_start is False

    def test_full_default_config(self) -> None:
        config = PrometheusConfig()
        assert config.llm.provider == "anthropic"
        assert config.drives.curiosity.decay_rate == 0.003
        assert config.identity.name == "Prometheus"


class TestLoadConfig:
    """Tests for loading config from YAML files."""

    def test_load_minimal_config(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({
            "llm": {"provider": "ollama", "model": "llama3.1"},
        }))
        config = load_config(config_file)
        assert config.llm.provider == "ollama"
        assert config.llm.model == "llama3.1"
        # Defaults still work
        assert config.drives.curiosity.decay_rate == 0.003

    def test_load_full_config(self, tmp_path: Path) -> None:
        config_data = {
            "llm": {
                "provider": "openai",
                "model": "gpt-4o",
                "api_key": "test-key",
                "temperature": 0.5,
            },
            "identity": {
                "name": "TestEntity",
                "openness": 0.9,
            },
            "consciousness": {
                "base_tick_rate": 3.0,
            },
        }
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump(config_data))
        config = load_config(config_file)
        assert config.llm.provider == "openai"
        assert config.llm.temperature == 0.5
        assert config.identity.name == "TestEntity"
        assert config.consciousness.base_tick_rate == 3.0

    def test_load_persistence_config(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({
            "persistence": {
                "enabled": True,
                "path": "state/self.json",
                "snapshot_interval_ticks": 5,
                "snapshot_before_risky_ops": False,
                "fresh_start": True,
            },
        }))
        config = load_config(config_file)
        assert config.persistence.path == "state/self.json"
        assert config.persistence.snapshot_interval_ticks == 5
        assert config.persistence.snapshot_before_risky_ops is False
        assert config.persistence.fresh_start is True

    def test_load_config_with_env_vars(self, tmp_path: Path) -> None:
        os.environ["TEST_CONFIG_API_KEY"] = "sk-secret"
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({
            "llm": {
                "provider": "anthropic",
                "api_key": "${TEST_CONFIG_API_KEY}",
            },
        }))
        config = load_config(config_file)
        assert config.llm.api_key == "sk-secret"
        del os.environ["TEST_CONFIG_API_KEY"]

    def test_example_config_is_loadable(self) -> None:
        """config.example.yaml is the documented default — it must parse."""
        example = Path(__file__).resolve().parents[1] / "config.example.yaml"
        config = load_config(example)
        assert config.persistence.enabled is True
        assert config.persistence.snapshot_interval_ticks == 12

    def test_example_config_does_not_publish_the_api(self) -> None:
        """The documented default must not expose the unauthenticated API."""
        example = Path(__file__).resolve().parents[1] / "config.example.yaml"
        config = load_config(example)
        assert config.server.host == "127.0.0.1"

    def test_example_config_documents_two_distinct_endpoints(self) -> None:
        """The documented deployment is two independent single-GPU vLLM servers."""
        example = Path(__file__).resolve().parents[1] / "config.example.yaml"
        config = load_config(example)
        primary = config.llm.resolve_primary()
        background = config.llm.resolve_background()

        assert primary.provider == "vllm"
        assert config.llm.has_distinct_background()
        assert primary.base_url != background.base_url
        # Shared defaults reach both endpoints.
        assert primary.timeout == background.timeout == 300.0

    def test_load_missing_config(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_load_empty_config(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text("")
        config = load_config(config_file)
        # Should return all defaults
        assert config.llm.provider == "anthropic"

    def test_drive_config_override(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({
            "drives": {
                "curiosity": {
                    "initial_value": 0.5,
                    "decay_rate": 0.05,
                    "threshold": 0.8,
                    "satisfaction_rate": 0.4,
                    "weight": 1.2,
                },
            },
        }))
        config = load_config(config_file)
        assert config.drives.curiosity.initial_value == 0.5
        assert config.drives.curiosity.decay_rate == 0.05
        assert config.drives.curiosity.threshold == 0.8


class TestEndpointResolution:
    """Tests for `llm.primary` / `llm.background` endpoint resolution.

    The foreground and background minds run on separate vLLM servers. Fields at
    the top of the `llm` block are shared defaults; each endpoint block
    overrides only what it names; `background` falls back to `primary` entirely
    when unset.
    """

    def test_flat_config_resolves_to_itself(self) -> None:
        config = LLMConfig(provider="ollama", model="qwen3", base_url="http://localhost:11434")

        primary = config.resolve_primary()
        assert primary.provider == "ollama"
        assert primary.model == "qwen3"
        assert primary.base_url == "http://localhost:11434"
        assert primary.role == "primary"

    def test_background_falls_back_to_primary_when_unset(self) -> None:
        config = LLMConfig(
            provider="vllm",
            primary={"base_url": "http://gpu0:8000/v1", "model": "thinker"},
        )

        background = config.resolve_background()
        assert background.base_url == "http://gpu0:8000/v1"
        assert background.model == "thinker"
        assert background.role == "background"
        assert config.has_distinct_background() is False

    def test_background_falls_back_to_the_flat_block_too(self) -> None:
        config = LLMConfig(provider="vllm", base_url="http://only:8000/v1", model="single")

        assert config.resolve_background().base_url == "http://only:8000/v1"
        assert config.resolve_background().model == "single"

    def test_endpoint_blocks_inherit_shared_defaults(self) -> None:
        config = LLMConfig(
            provider="vllm",
            api_key="shared",
            timeout=300.0,
            temperature=0.8,
            decision_temperature=0.2,
            primary={"base_url": "http://gpu0:8000/v1", "model": "thinker"},
            background={"base_url": "http://gpu1:8001/v1", "model": "dreamer",
                        "temperature": 0.9},
        )

        primary = config.resolve_primary()
        background = config.resolve_background()

        assert (primary.api_key, background.api_key) == ("shared", "shared")
        assert (primary.timeout, background.timeout) == (300.0, 300.0)
        assert primary.decision_temperature == background.decision_temperature == 0.2
        # Only the field the block names is overridden.
        assert primary.temperature == 0.8
        assert background.temperature == 0.9

    def test_endpoint_may_override_provider(self) -> None:
        """Nothing forces both minds onto the same provider."""
        config = LLMConfig(
            provider="vllm",
            primary={"base_url": "http://gpu0:8000/v1"},
            background={"provider": "ollama", "base_url": "http://localhost:11434"},
        )

        assert config.resolve_primary().provider == "vllm"
        assert config.resolve_background().provider == "ollama"

    def test_defaults_of_an_endpoint_block_do_not_shadow_shared_values(self) -> None:
        """A block's pydantic defaults must not masquerade as operator intent."""
        config = LLMConfig(
            provider="vllm", model="shared-model", temperature=0.35,
            primary={"base_url": "http://gpu0:8000/v1"},
        )

        primary = config.resolve_primary()
        assert primary.model == "shared-model"
        assert primary.temperature == 0.35

    def test_resolution_does_not_mutate_the_source_config(self) -> None:
        config = LLMConfig(
            provider="vllm",
            model="shared",
            primary={"model": "thinker"},
        )
        config.resolve_primary()

        assert config.model == "shared"
        assert config.primary is not None and config.primary.model == "thinker"
        assert config.resolve_primary().primary is None

    def test_role_in_yaml_is_ignored(self) -> None:
        """`role` is derived from which endpoint you resolved, never declared."""
        config = LLMConfig(provider="vllm", role="whatever",
                           primary={"role": "nonsense", "base_url": "http://gpu0:8000/v1"})

        assert config.resolve_primary().role == "primary"
        assert config.resolve_background().role == "background"

    def test_nested_endpoint_blocks_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="endpoint blocks are leaves"):
            LLMConfig(provider="vllm", primary={"background": {"model": "x"}})

    def test_endpoints_load_from_yaml_with_env_interpolation(self, tmp_path: Path) -> None:
        os.environ["TEST_VLLM_KEY"] = "sk-vllm"
        os.environ["TEST_VLLM_HOST"] = "10.0.0.5"
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({
            "llm": {
                "provider": "vllm",
                "api_key": "${TEST_VLLM_KEY}",
                "primary": {"base_url": "http://${TEST_VLLM_HOST}:8000/v1",
                            "model": "thinker"},
                "background": {"base_url": "http://${TEST_VLLM_HOST}:8001/v1",
                               "model": "dreamer"},
            },
        }))

        config = load_config(config_file)
        primary = config.llm.resolve_primary()
        background = config.llm.resolve_background()

        assert primary.base_url == "http://10.0.0.5:8000/v1"
        assert background.base_url == "http://10.0.0.5:8001/v1"
        assert primary.api_key == background.api_key == "sk-vllm"
        del os.environ["TEST_VLLM_KEY"]
        del os.environ["TEST_VLLM_HOST"]

    def test_extra_params_default_to_empty(self) -> None:
        assert LLMConfig().extra_params == {}
        assert LLMConfig(extra_params={"top_p": 0.9}).resolve_primary().extra_params == {
            "top_p": 0.9,
        }
