"""Unit tests for src.config API-key resolution (env first, secrets fallback)."""

import sys
import types

import pytest

from src import config as config_module


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return monkeypatch


def _fake_streamlit(secrets: dict | None, *, raises: bool = False):
    """Install a stub ``streamlit`` module exposing ``st.secrets``."""
    module = types.ModuleType("streamlit")
    if raises:
        class _Secrets:
            def get(self, *_a, **_k):
                raise RuntimeError("no streamlit runtime")
        module.secrets = _Secrets()
    else:
        module.secrets = secrets or {}
    sys.modules["streamlit"] = module
    return module


@pytest.fixture
def restore_streamlit():
    original = sys.modules.get("streamlit")
    yield
    if original is None:
        sys.modules.pop("streamlit", None)
    else:
        sys.modules["streamlit"] = original


def test_env_var_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, restore_streamlit
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "env-key")
    _fake_streamlit({"GROQ_API_KEY": "secret-key"})
    assert config_module._read_groq_api_key() == "env-key"


def test_secrets_used_when_env_missing(
    clean_env, restore_streamlit
) -> None:
    _fake_streamlit({"GROQ_API_KEY": "secret-key"})
    assert config_module._read_groq_api_key() == "secret-key"


def test_empty_env_falls_back_to_secrets(
    monkeypatch: pytest.MonkeyPatch, restore_streamlit
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    _fake_streamlit({"GROQ_API_KEY": "secret-key"})
    assert config_module._read_groq_api_key() == "secret-key"


def test_no_key_anywhere_returns_empty(
    clean_env, restore_streamlit
) -> None:
    _fake_streamlit({})
    assert config_module._read_groq_api_key() == ""


def test_secrets_failure_returns_empty(
    clean_env, restore_streamlit
) -> None:
    _fake_streamlit(None, raises=True)
    assert config_module._read_groq_api_key() == ""


def test_no_streamlit_module_returns_empty(
    clean_env, restore_streamlit
) -> None:
    """Outside Streamlit (and with no env key) resolution yields ''."""
    sys.modules.pop("streamlit", None)
    assert config_module._read_groq_api_key() == ""


# ---------------------------------------------------------------------------
# GROQ_MODEL resolution
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_model_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    return monkeypatch


def test_model_env_var_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, restore_streamlit
) -> None:
    monkeypatch.setenv("GROQ_MODEL", "env-model")
    _fake_streamlit({"GROQ_MODEL": "secret-model"})
    assert config_module._read_groq_model() == "env-model"


def test_model_secrets_used_when_env_missing(
    clean_model_env, restore_streamlit
) -> None:
    _fake_streamlit({"GROQ_MODEL": "secret-model"})
    assert config_module._read_groq_model() == "secret-model"


def test_model_empty_env_falls_back_to_secrets(
    monkeypatch: pytest.MonkeyPatch, restore_streamlit
) -> None:
    monkeypatch.setenv("GROQ_MODEL", "")
    _fake_streamlit({"GROQ_MODEL": "secret-model"})
    assert config_module._read_groq_model() == "secret-model"


def test_model_default_when_nothing_configured(
    clean_model_env, restore_streamlit
) -> None:
    _fake_streamlit({})
    assert (
        config_module._read_groq_model()
        == config_module._DEFAULT_GROQ_MODEL
    )


def test_model_default_when_secrets_fail(
    clean_model_env, restore_streamlit
) -> None:
    _fake_streamlit(None, raises=True)
    assert (
        config_module._read_groq_model()
        == config_module._DEFAULT_GROQ_MODEL
    )


def test_model_default_value_is_gpt_oss_120b() -> None:
    assert config_module._DEFAULT_GROQ_MODEL == "openai/gpt-oss-120b"
