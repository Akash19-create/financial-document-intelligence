"""Unit tests for src.embeddings using a mocked SentenceTransformer."""

import numpy as np
import pytest

from src import embeddings
from src.config import EMBEDDING_MODEL

EMBEDDING_DIM = 384


class _FakeSentenceTransformer:
    """Deterministic local substitute for SentenceTransformer."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.calls: list[tuple[object, dict]] = []

    def encode(self, data, **kwargs) -> np.ndarray:
        self.calls.append((data, kwargs))
        if isinstance(data, list):
            vectors = np.zeros((len(data), EMBEDDING_DIM), dtype=np.float32)
            for idx in range(len(data)):
                vectors[idx, idx % EMBEDDING_DIM] = 1.0
            return vectors
        vector = np.zeros((EMBEDDING_DIM,), dtype=np.float32)
        vector[0] = 1.0
        return vector


@pytest.fixture(autouse=True)
def reset_embedding_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure every test starts without a cached SentenceTransformer model."""
    monkeypatch.setattr(embeddings, "_model", None)


def _install_fake_model(monkeypatch: pytest.MonkeyPatch) -> list[_FakeSentenceTransformer]:
    created: list[_FakeSentenceTransformer] = []

    def _factory(model_name: str) -> _FakeSentenceTransformer:
        instance = _FakeSentenceTransformer(model_name)
        created.append(instance)
        return instance

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", _factory
    )
    return created


def test_embed_documents_shape_dtype_and_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_model(monkeypatch)

    result = embeddings.embed_documents(["doc one", "doc two", "doc three"])

    assert isinstance(result, np.ndarray)
    assert result.shape == (3, EMBEDDING_DIM)
    assert result.dtype == np.float32
    assert len(created) == 1
    assert created[0].model_name == EMBEDDING_MODEL
    _, kwargs = created[0].calls[0]
    assert kwargs == {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
        "batch_size": 16,
    }


def test_embed_query_shape_dtype_and_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_model(monkeypatch)

    result = embeddings.embed_query("What was total revenue?")

    assert isinstance(result, np.ndarray)
    assert result.shape == (EMBEDDING_DIM,)
    assert result.dtype == np.float32
    assert len(created) == 1
    _, kwargs = created[0].calls[0]
    assert kwargs == {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }


def test_model_singleton_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install_fake_model(monkeypatch)

    embeddings.embed_documents(["first"])
    embeddings.embed_documents(["second"])
    embeddings.embed_query("third")

    assert len(created) == 1
    assert len(created[0].calls) == 3


@pytest.mark.parametrize("bad_input", [None, "single string", 123, ("tuple",)])
def test_embed_documents_non_list_raises_type_error(bad_input) -> None:
    with pytest.raises(TypeError, match="Expected a list of strings"):
        embeddings.embed_documents(bad_input)


def test_embed_documents_non_string_item_raises_type_error() -> None:
    with pytest.raises(TypeError, match="not a string"):
        embeddings.embed_documents(["valid", 42])


def test_embed_documents_empty_list_raises_value_error() -> None:
    with pytest.raises(ValueError, match="at least one string"):
        embeddings.embed_documents([])


@pytest.mark.parametrize("bad_texts", [[""], ["valid", "   \n\t  "]])
def test_embed_documents_blank_item_raises_value_error(bad_texts: list[str]) -> None:
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        embeddings.embed_documents(bad_texts)


@pytest.mark.parametrize("bad_input", [None, ["list"], 99])
def test_embed_query_non_string_raises_type_error(bad_input) -> None:
    with pytest.raises(TypeError, match="Expected a string"):
        embeddings.embed_query(bad_input)


@pytest.mark.parametrize("bad_text", ["", "   \t\n  "])
def test_embed_query_empty_or_whitespace_raises_value_error(bad_text: str) -> None:
    with pytest.raises(ValueError, match="at least one non-whitespace character"):
        embeddings.embed_query(bad_text)


def test_model_load_failure_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail(_model_name: str) -> None:
        raise OSError("offline cache unavailable")

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", _fail
    )

    with pytest.raises(RuntimeError, match=EMBEDDING_MODEL):
        embeddings.embed_query("test query")


def test_embed_documents_encode_failure_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenModel:
        def encode(self, _data, **_kwargs):
            raise ValueError("encoder failure")

    monkeypatch.setattr(embeddings, "_model", _BrokenModel())

    with pytest.raises(RuntimeError, match="Failed to embed 2 text"):
        embeddings.embed_documents(["a", "b"])


def test_embed_query_encode_failure_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenModel:
        def encode(self, _data, **_kwargs):
            raise ValueError("encoder failure")

    monkeypatch.setattr(embeddings, "_model", _BrokenModel())

    with pytest.raises(RuntimeError, match="Failed to embed query text"):
        embeddings.embed_query("hello")
