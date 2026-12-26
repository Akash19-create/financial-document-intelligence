"""
test_document_deletion.py
-------------------------
Targeted tests for the document-deletion feature:

  src.vector_store.VectorStore.remove_document  — remove one PDF and all of
                                                   its chunks from the store.
  app._delete_indexed_document /
  app._persist_store_after_removal              — UI-side helpers that remove
                                                   a document and persist the
                                                   result safely.
  app._get_indexed_file_summary                 — per-document summary used by
                                                   the sidebar to expose hashes.

Isolation
---------
An autouse fixture redirects every persistence path to ``tmp_path`` and mocks
the embedding functions, so no real uploaded PDF, the real vector store, or
any external API is ever touched.  Persistence paths are patched in both the
``src.vector_store`` and ``app`` namespaces because ``app`` imported the path
constants by value at import time.
"""

import numpy as np
import pytest
from langchain_core.documents import Document
from pathlib import Path

import app
from src import vector_store as vs_module
from src.vector_store import VectorStore

HASH_A = "a" * 64
HASH_B = "b" * 64


# ---------------------------------------------------------------------------
# Deterministic fake embeddings (4-D unit vectors keyed on content)
# ---------------------------------------------------------------------------

def _fake_vector(text: str) -> np.ndarray:
    lower = text.lower()
    if "revenue" in lower:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if "risk" in lower:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    if "cash" in lower:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _fake_embed_documents(texts: list[str]) -> np.ndarray:
    return np.vstack([_fake_vector(text) for text in texts]).astype(np.float32)


def _fake_embed_query(text: str) -> np.ndarray:
    return _fake_vector(text)


def _make_doc(text: str, source: str = "report.pdf", page: int = 1) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": page})


# ---------------------------------------------------------------------------
# Isolation fixture
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect store paths to tmp_path and mock embeddings for every test."""
    store_dir = tmp_path / "vector_store"
    index_path = store_dir / "index.faiss"
    metadata_path = store_dir / "metadata.pkl"
    manifest_path = store_dir / "manifest.json"

    for module in (vs_module, app):
        monkeypatch.setattr(module, "VECTOR_STORE_DIR", store_dir, raising=False)
        monkeypatch.setattr(module, "INDEX_PATH", index_path, raising=False)
        monkeypatch.setattr(module, "METADATA_PATH", metadata_path, raising=False)
        monkeypatch.setattr(module, "MANIFEST_PATH", manifest_path, raising=False)

    monkeypatch.setattr(vs_module, "embed_documents", _fake_embed_documents)
    monkeypatch.setattr(vs_module, "embed_query", _fake_embed_query)
    return store_dir


# ---------------------------------------------------------------------------
# 1 & 2. Deleting one document removes all of its chunks
# ---------------------------------------------------------------------------

def test_remove_one_document_among_many() -> None:
    vs = VectorStore()
    vs.add_documents(
        [
            _make_doc("Revenue grew strongly.", source="a.pdf", page=1),
            _make_doc("Revenue outlook positive.", source="a.pdf", page=2),
        ],
        HASH_A,
    )
    vs.add_documents(
        [_make_doc("Cash reserves are healthy.", source="b.pdf", page=1)],
        HASH_B,
    )

    removed = vs.remove_document(HASH_A)

    assert removed == 2
    assert vs.index is not None
    assert vs.index.ntotal == 1
    assert len(vs.documents) == 1
    assert vs.document_hashes == [HASH_B]
    assert vs.file_hashes == {HASH_B}


def test_remove_document_removes_all_of_its_chunks() -> None:
    vs = VectorStore()
    vs.add_documents(
        [
            _make_doc(f"Revenue chunk {i}.", source="a.pdf", page=i)
            for i in (1, 2, 3)
        ],
        HASH_A,
    )
    vs.add_documents([_make_doc("Risk factor.", source="b.pdf", page=1)], HASH_B)

    removed = vs.remove_document(HASH_A)

    assert removed == 3
    assert all(h == HASH_B for h in vs.document_hashes)
    assert vs.index.ntotal == 1
    assert vs.file_hashes == {HASH_B}


def test_remove_document_is_case_insensitive() -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)
    vs.add_documents([_make_doc("Cash.", source="b.pdf", page=1)], HASH_B)

    removed = vs.remove_document(HASH_A.upper())

    assert removed == 1
    assert vs.file_hashes == {HASH_B}


# ---------------------------------------------------------------------------
# 3. Other documents remain searchable and unchanged
# ---------------------------------------------------------------------------

def test_other_documents_remain_searchable_and_unchanged() -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue up.", source="a.pdf", page=1)], HASH_A)
    b_doc = _make_doc("Cash reserves.", source="b.pdf", page=5)
    vs.add_documents([b_doc], HASH_B)

    vs.remove_document(HASH_A)

    results = vs.search("cash", k=1)
    assert len(results) == 1
    assert results[0].metadata == {"source": "b.pdf", "page": 5}
    # The surviving Document object is returned unchanged (same identity).
    assert vs.documents == [b_doc]
    assert vs.documents[0] is b_doc


# ---------------------------------------------------------------------------
# 4. Deleting the final document yields a valid empty state
# ---------------------------------------------------------------------------

def test_remove_final_document_yields_valid_empty_state() -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue up.", source="a.pdf", page=1)], HASH_A)

    vs.remove_document(HASH_A)

    assert vs.index is None
    assert vs.documents == []
    assert vs.document_hashes == []
    assert vs.file_hashes == set()

    with pytest.raises(ValueError, match="vector store is empty"):
        vs.search("revenue")

    assert app._get_indexed_file_summary(vs) == []


def test_delete_last_document_clears_persisted_files(isolated_store) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)
    vs.save()
    assert (isolated_store / "manifest.json").exists()

    outcome = app._delete_indexed_document(vs, HASH_A, "a.pdf")

    assert outcome["status"] == "success"
    assert vs.index is None
    assert not (isolated_store / "index.faiss").exists()
    assert not (isolated_store / "metadata.pkl").exists()
    assert not (isolated_store / "manifest.json").exists()

    # A fresh instance must load cleanly into an empty store.
    reloaded = VectorStore()
    reloaded.load()
    assert reloaded.index is None
    assert reloaded.documents == []
    assert reloaded.file_hashes == set()


# ---------------------------------------------------------------------------
# 5. Deleting an unknown / invalid hash
# ---------------------------------------------------------------------------

def test_remove_unknown_file_hash_raises_and_leaves_store_unchanged() -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)

    with pytest.raises(ValueError, match="not present"):
        vs.remove_document(HASH_B)

    assert vs.index.ntotal == 1
    assert vs.file_hashes == {HASH_A}


def test_remove_document_input_validation() -> None:
    vs = VectorStore()

    with pytest.raises(TypeError, match="file_hash must be a string"):
        vs.remove_document(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="64 hexadecimal"):
        vs.remove_document("not-a-valid-hash")


# ---------------------------------------------------------------------------
# 6. Persistence after deletion survives a reload
# ---------------------------------------------------------------------------

def test_persistence_after_deletion_survives_reload(isolated_store) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)
    vs.add_documents([_make_doc("Cash.", source="b.pdf", page=1)], HASH_B)
    vs.save()

    vs.remove_document(HASH_A)
    vs.save()

    reloaded = VectorStore()
    reloaded.load()

    assert reloaded.index is not None
    assert reloaded.index.ntotal == 1
    assert reloaded.file_hashes == {HASH_B}
    assert reloaded.document_hashes == [HASH_B]
    assert reloaded.documents[0].metadata["source"] == "b.pdf"
    assert reloaded.search("cash", k=1)[0].metadata["source"] == "b.pdf"


def test_app_delete_helper_persists_removal(isolated_store) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)
    vs.add_documents([_make_doc("Cash.", source="b.pdf", page=1)], HASH_B)
    vs.save()

    outcome = app._delete_indexed_document(vs, HASH_A, "a.pdf")

    assert outcome["status"] == "success"
    assert "1 chunk" in outcome["message"]

    reloaded = VectorStore()
    reloaded.load()
    assert reloaded.index.ntotal == 1
    assert reloaded.file_hashes == {HASH_B}


# ---------------------------------------------------------------------------
# 7. The store stays unchanged when deletion or persistence fails
# ---------------------------------------------------------------------------

def test_delete_helper_unknown_hash_leaves_store_unchanged(isolated_store) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)

    outcome = app._delete_indexed_document(vs, HASH_B, "b.pdf")

    assert outcome["status"] == "error"
    assert vs.index.ntotal == 1
    assert vs.file_hashes == {HASH_A}
    assert len(vs.documents) == 1


def test_delete_helper_restores_state_when_save_fails(
    isolated_store, monkeypatch
) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)
    vs.add_documents([_make_doc("Cash.", source="b.pdf", page=1)], HASH_B)

    def _fail_save() -> None:
        raise RuntimeError("simulated save failure")

    monkeypatch.setattr(vs, "save", _fail_save)

    outcome = app._delete_indexed_document(vs, HASH_A, "a.pdf")

    assert outcome["status"] == "error"
    # In-memory state was rolled back to the pre-deletion snapshot.
    assert vs.index.ntotal == 2
    assert vs.file_hashes == {HASH_A, HASH_B}
    assert vs.document_hashes == [HASH_A, HASH_B]
    assert len(vs.documents) == 2


def test_remove_document_index_failure_leaves_store_intact(monkeypatch) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue.", source="a.pdf", page=1)], HASH_A)
    vs.add_documents([_make_doc("Cash.", source="b.pdf", page=1)], HASH_B)

    def _boom(_index):
        raise RuntimeError("simulated FAISS failure")

    monkeypatch.setattr(vs_module.faiss, "clone_index", _boom)

    with pytest.raises(RuntimeError, match="simulated FAISS failure"):
        vs.remove_document(HASH_A)

    # The original index object was never mutated.
    assert vs.index.ntotal == 2
    assert vs.file_hashes == {HASH_A, HASH_B}
    assert vs.document_hashes == [HASH_A, HASH_B]


# ---------------------------------------------------------------------------
# 8. Similar filenames, different hashes -> only the right one is removed
# ---------------------------------------------------------------------------

def test_removes_correct_document_with_similar_filenames() -> None:
    vs = VectorStore()
    vs.add_documents(
        [_make_doc("Revenue fy23.", source="report_2023.pdf", page=1)], HASH_A
    )
    vs.add_documents(
        [_make_doc("Revenue fy24.", source="report_2024.pdf", page=1)], HASH_B
    )

    before = {
        item["source"]: item["file_hash"]
        for item in app._get_indexed_file_summary(vs)
    }
    assert before == {
        "report_2023.pdf": HASH_A,
        "report_2024.pdf": HASH_B,
    }

    vs.remove_document(HASH_A)

    remaining = app._get_indexed_file_summary(vs)
    assert [item["source"] for item in remaining] == ["report_2024.pdf"]
    assert remaining[0]["file_hash"] == HASH_B
    assert vs.file_hashes == {HASH_B}


def test_indexed_summary_reports_pages_chunks_and_hash() -> None:
    vs = VectorStore()
    vs.add_documents(
        [
            _make_doc("Revenue.", source="a.pdf", page=1),
            _make_doc("Revenue more.", source="a.pdf", page=2),
        ],
        HASH_A,
    )
    vs.add_documents([_make_doc("Cash.", source="b.pdf", page=1)], HASH_B)

    summary = app._get_indexed_file_summary(vs)

    by_source = {item["source"]: item for item in summary}
    assert by_source["a.pdf"] == {
        "file_hash": HASH_A,
        "source": "a.pdf",
        "pages": 2,
        "chunks": 2,
    }
    assert by_source["b.pdf"] == {
        "file_hash": HASH_B,
        "source": "b.pdf",
        "pages": 1,
        "chunks": 1,
    }
