from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
import yaml

from llm_router.config import ProviderConfig, RouterConfig


class TestProviderConfig:
    def test_api_key_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        config = ProviderConfig(name="openai")
        assert config.api_key == "env-key"

    def test_api_key_explicit(self) -> None:
        config = ProviderConfig(name="openai", api_key="explicit-key")
        assert config.api_key == "explicit-key"

    def test_default_values(self) -> None:
        config = ProviderConfig(name="test")
        assert config.max_requests_per_minute == 60
        assert config.max_retries == 3
        assert config.timeout_seconds == 60.0
        assert config.enabled is True
        assert config.priority == 10
        assert config.weight == 1.0

    def test_invalid_name(self) -> None:
        config = ProviderConfig(name="unknown", api_key="key")
        assert config.name == "unknown"


class TestRouterConfig:
    def test_default_config(self) -> None:
        config = RouterConfig()
        assert config.strategy == "latency"
        assert config.default_provider == ""
        assert len(config.providers) == 0

    def test_get_provider(self) -> None:
        config = RouterConfig(
            providers=[
                ProviderConfig(name="openai", api_key="key1"),
                ProviderConfig(name="anthropic", api_key="key2"),
            ]
        )
        p = config.get_provider("openai")
        assert p is not None
        assert p.name == "openai"
        assert config.get_provider("nonexistent") is None

    def test_get_enabled_providers(self) -> None:
        config = RouterConfig(
            providers=[
                ProviderConfig(name="openai", api_key="key1"),
                ProviderConfig(name="gemini", api_key="key2", enabled=False),
            ]
        )
        enabled = config.get_enabled_providers()
        assert len(enabled) == 1
        assert enabled[0].name == "openai"

    def test_from_yaml(self) -> None:
        data = {
            "providers": [
                {"name": "openai", "api_key": "test-key", "models": ["gpt-4"]},
            ],
            "strategy": "cost",
        }
        with NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(data, f)
            path = f.name
        try:
            config = RouterConfig.from_yaml(path)
            assert config.strategy == "cost"
            assert len(config.providers) == 1
            assert config.providers[0].name == "openai"
        finally:
            os.unlink(path)

    def test_from_yaml_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            RouterConfig.from_yaml("/nonexistent/path.yaml")

    def test_from_dict(self) -> None:
        data = {
            "providers": [{"name": "anthropic", "api_key": "key"}],
            "strategy": "round_robin",
        }
        config = RouterConfig.from_dict(data)
        assert config.strategy == "round_robin"
        assert len(config.providers) == 1
