"""Unit tests for src.vector_store.VectorStore using isolated tmp_path storage."""

import hashlib
import json
import pickle
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document

from src import vector_store as vs_module
from src.vector_store import VectorStore

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_UPPER_A = "A" * 64


def _fake_vector(text: str) -> np.ndarray:
    """Return a deterministic 4D unit vector based on keywords."""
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(store_dir: Path, generation: int = 1) -> None:
    manifest = {
        "generation": generation,
        "index_sha256": _sha256(store_dir / "index.faiss"),
        "metadata_sha256": _sha256(store_dir / "metadata.pkl"),
    }
    (store_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def isolated_store_and_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Redirect persistence paths to tmp_path and mock embedding calls."""
    store_dir = tmp_path / "vector_store"
    monkeypatch.setattr(vs_module, "VECTOR_STORE_DIR", store_dir)
    monkeypatch.setattr(vs_module, "INDEX_PATH", store_dir / "index.faiss")
    monkeypatch.setattr(vs_module, "METADATA_PATH", store_dir / "metadata.pkl")
    monkeypatch.setattr(vs_module, "MANIFEST_PATH", store_dir / "manifest.json")
    monkeypatch.setattr(vs_module, "embed_documents", _fake_embed_documents)
    monkeypatch.setattr(vs_module, "embed_query", _fake_embed_query)
    return store_dir


def test_add_documents_populates_index_and_metadata() -> None:
    vs = VectorStore()
    docs = [
        _make_doc("Revenue increased by 12%.", source="fy25.pdf", page=1),
        _make_doc("Key risk factors disclosed.", source="fy25.pdf", page=2),
    ]

    vs.add_documents(docs, HASH_UPPER_A)

    assert vs.index is not None
    assert vs.index.ntotal == 2
    assert len(vs.documents) == 2
    assert vs.document_hashes == [HASH_A, HASH_A]
    assert vs.file_hashes == {HASH_A}


def test_search_returns_most_relevant_documents_and_respects_k() -> None:
    vs = VectorStore()
    docs = [
        _make_doc("Operating risk summary.", source="a.pdf", page=1),
        _make_doc("Total revenue reached 500M.", source="a.pdf", page=2),
        _make_doc("Cash equivalents totaled 80M.", source="a.pdf", page=3),
    ]
    vs.add_documents(docs, HASH_A)

    top_one = vs.search("What was total revenue?", k=1)
    assert len(top_one) == 1
    assert "revenue" in top_one[0].page_content.lower()

    capped = vs.search("revenue", k=10)
    assert len(capped) == 3


def test_search_empty_store_and_invalid_inputs() -> None:
    vs = VectorStore()

    with pytest.raises(ValueError, match="vector store is empty"):
        vs.search("revenue")

    vs.add_documents([_make_doc("Revenue note.")], HASH_A)

    with pytest.raises(TypeError, match="query must be a string"):
        vs.search(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="query cannot be empty"):
        vs.search("   ")
    with pytest.raises(ValueError, match="k must be a positive integer"):
        vs.search("revenue", k=0)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        vs.search("revenue", k=True)


def test_duplicate_file_hash_rejected_case_insensitive() -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue data.")], HASH_A)

    with pytest.raises(ValueError, match="already been added"):
        vs.add_documents([_make_doc("Revenue copy.")], HASH_UPPER_A)

    assert vs.index.ntotal == 1
    assert len(vs.documents) == 1
    assert len(vs.document_hashes) == 1
    assert vs.file_hashes == {HASH_A}


@pytest.mark.parametrize(
    "bad_doc",
    [
        Document(page_content="   ", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Valid text.", metadata={"page": 1}),
        Document(page_content="Valid text.", metadata={"source": "  ", "page": 1}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf"}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": 0}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": -3}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": True}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": "1"}),
    ],
)
def test_invalid_document_metadata_rejected(bad_doc: Document) -> None:
    vs = VectorStore()

    with pytest.raises(ValueError):
        vs.add_documents([bad_doc], HASH_A)

    assert vs.index is None
    assert vs.documents == []
    assert vs.file_hashes == set()


def test_invalid_documents_container_and_hash_rejected() -> None:
    vs = VectorStore()
    valid_doc = _make_doc("Valid text.")

    with pytest.raises(TypeError, match="must be a list"):
        vs.add_documents("not a list", HASH_A)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty document list"):
        vs.add_documents([], HASH_A)
    with pytest.raises(TypeError, match="not a LangChain Document"):
        vs.add_documents(["not a doc"], HASH_A)  # type: ignore[list-item]
    with pytest.raises(TypeError, match="file_hash must be a string"):
        vs.add_documents([valid_doc], 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="64 hexadecimal characters"):
        vs.add_documents([valid_doc], "abc123")


def test_embedding_dimension_mismatch_on_add_and_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue overview.")], HASH_A)

    monkeypatch.setattr(
        vs_module,
        "embed_documents",
        lambda texts: np.ones((len(texts), 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="dimension does not match"):
        vs.add_documents([_make_doc("Risk overview.")], HASH_B)

    assert vs.index.ntotal == 1
    assert len(vs.documents) == 1
    assert vs.file_hashes == {HASH_A}

    monkeypatch.setattr(
        vs_module,
        "embed_query",
        lambda _text: np.ones((3,), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="dimension does not match"):
        vs.search("revenue")


def test_non_finite_embedding_rejected_without_mutating_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue overview.")], HASH_A)

    monkeypatch.setattr(
        vs_module,
        "embed_documents",
        lambda texts: np.full((len(texts), 4), np.nan, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="invalid numeric values"):
        vs.add_documents([_make_doc("Cash overview.")], HASH_B)

    assert vs.index.ntotal == 1
    assert len(vs.documents) == 1
    assert len(vs.document_hashes) == 1
    assert vs.file_hashes == {HASH_A}


def test_save_and_load_persist_across_new_instance(
    isolated_store_and_embeddings: Path,
) -> None:
    store_dir = isolated_store_and_embeddings
    vs = VectorStore()
    vs.add_documents(
        [_make_doc("Total revenue was 100M.", source="first.pdf", page=1)],
        HASH_A,
    )
    vs.save()

    assert (store_dir / "index.faiss").exists()
    assert (store_dir / "metadata.pkl").exists()
    manifest_v1 = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_v1["generation"] == 1

    reloaded = VectorStore()
    reloaded.load()

    assert reloaded.index is not None
    assert reloaded.index.ntotal == 1
    assert len(reloaded.documents) == 1
    assert reloaded.documents[0].metadata == {"source": "first.pdf", "page": 1}
    assert reloaded.document_hashes == [HASH_A]
    assert reloaded.file_hashes == {HASH_A}
    results = reloaded.search("revenue", k=1)
    assert results[0].metadata["source"] == "first.pdf"

    reloaded.add_documents(
        [_make_doc("Cash balance was 40M.", source="second.pdf", page=3)],
        HASH_B,
    )
    reloaded.save()

    manifest_v2 = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_v2["generation"] == 2

    reloaded_again = VectorStore()
    reloaded_again.load()
    assert reloaded_again.index.ntotal == 2
    assert reloaded_again.file_hashes == {HASH_A, HASH_B}


def test_load_when_all_files_absent_starts_empty() -> None:
    vs = VectorStore()
    vs.load()

    assert vs.index is None
    assert vs.documents == []
    assert vs.document_hashes == []
    assert vs.file_hashes == set()


def test_save_empty_store_raises_value_error() -> None:
    vs = VectorStore()

    with pytest.raises(ValueError, match="Cannot save an empty"):
        vs.save()


def test_inconsistent_counts_rejected_by_save_and_add_documents() -> None:
    vs = VectorStore()
    doc = _make_doc("Revenue note.")
    vs.add_documents([doc], HASH_A)

    vs.documents = []
    with pytest.raises(
        RuntimeError,
        match=r"Index and document counts do not match.*index\.ntotal=1.*documents=0.*document_hashes=1",
    ):
        vs.save()

    with pytest.raises(
        RuntimeError,
        match=r"Index and document counts do not match.*index\.ntotal=1.*documents=0.*document_hashes=1",
    ):
        vs.add_documents([_make_doc("Risk note.")], HASH_B)

    vs.documents = [doc]
    vs.document_hashes = []
    with pytest.raises(
        RuntimeError,
        match=r"Document hash count does not match document count.*index\.ntotal=1.*documents=1.*document_hashes=0",
    ):
        vs.save()


def test_incomplete_persistence_files_rejected_on_load(
    isolated_store_and_embeddings: Path,
) -> None:
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue note.")], HASH_A)
    vs.save()

    (isolated_store_and_embeddings / "manifest.json").unlink()

    loaded = VectorStore()
    with pytest.raises(RuntimeError, match="incomplete.*manifest.json"):
        loaded.load()

    assert loaded.index is None
    assert loaded.documents == []


def test_corrupted_manifest_and_digest_mismatch_rejected(
    isolated_store_and_embeddings: Path,
) -> None:
    store_dir = isolated_store_and_embeddings
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue note.")], HASH_A)
    vs.save()

    manifest_path = store_dir / "manifest.json"
    original_manifest = manifest_path.read_text(encoding="utf-8")

    manifest_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Could not read manifest"):
        VectorStore().load()

    manifest_path.write_text(original_manifest, encoding="utf-8")

    index_path = store_dir / "index.faiss"
    original_index = index_path.read_bytes()
    index_path.write_bytes(original_index + b"x")
    with pytest.raises(RuntimeError, match="index.faiss digest mismatch"):
        VectorStore().load()
    index_path.write_bytes(original_index)

    metadata_path = store_dir / "metadata.pkl"
    original_metadata = metadata_path.read_bytes()
    metadata_path.write_bytes(original_metadata + b"x")
    with pytest.raises(RuntimeError, match="metadata.pkl digest mismatch"):
        VectorStore().load()
    metadata_path.write_bytes(original_metadata)


def test_corrupted_metadata_payload_with_matching_manifest_rejected(
    isolated_store_and_embeddings: Path,
) -> None:
    store_dir = isolated_store_and_embeddings
    vs = VectorStore()
    vs.add_documents([_make_doc("Revenue note.")], HASH_A)
    vs.save()

    metadata_path = store_dir / "metadata.pkl"
    with metadata_path.open("rb") as fh:
        payload = pickle.load(fh)

    payload["count"] = 2
    with metadata_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    _write_manifest(store_dir, generation=2)

    with pytest.raises(
        ValueError,
        match=r"Stored document count is inconsistent.*count=2.*documents=1",
    ):
        VectorStore().load()


def test_concurrent_add_documents_preserves_count_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _slow_embed(texts: list[str]) -> np.ndarray:
        time.sleep(0.05)
        return _fake_embed_documents(texts)

    monkeypatch.setattr(vs_module, "embed_documents", _slow_embed)

    vs = VectorStore()
    errors: list[BaseException] = []

    def _worker(text: str, file_hash: str) -> None:
        try:
            vs.add_documents([_make_doc(text, source=f"{file_hash[:6]}.pdf")], file_hash)
        except BaseException as exc:
            errors.append(exc)

    thread_one = threading.Thread(target=_worker, args=("Revenue Q1", HASH_A))
    thread_two = threading.Thread(target=_worker, args=("Risk Q2", HASH_B))
    thread_one.start()
    thread_two.start()
    thread_one.join()
    thread_two.join()

    assert errors == []
    assert vs.index is not None
    assert vs.index.ntotal == 2
    assert len(vs.documents) == 2
    assert len(vs.document_hashes) == 2
    assert vs.file_hashes == {HASH_A, HASH_B}

    vs.save()


# ---------------------------------------------------------------------------
# Phase 6 — hybrid retrieval (dense FAISS + sparse BM25 + RRF)
# ---------------------------------------------------------------------------

HASH_C = "c" * 64
HASH_D = "d" * 64


def _tokens(text: str) -> list[str]:
    return vs_module._bm25_tokens(text)


def _populate(vs: VectorStore, pairs: list[tuple], start: int = 0) -> None:
    """Add each (text, source, page) triple as its own indexed file."""
    for offset, (text, source, page) in enumerate(pairs, start=start):
        vs.add_documents(
            [_make_doc(text, source=source, page=page)],
            f"{offset + 1:064x}",
        )


class TestBM25Tokenizer:
    def test_currency_and_plain_numbers_equivalent(self) -> None:
        for text in ("₹1,075", "₹ 1,075", "$1,075", "1075", "1,075"):
            assert _tokens(text) == ["1075"], text

    def test_signed_and_decimal_canonicalisation(self) -> None:
        toks = _tokens("(1,075)")
        assert "-1075" in toks
        assert "1075" in toks
        assert _tokens("1075.50") == ["1075.5"]
        assert _tokens("1075.5") == ["1075.5"]
        # 1.075 is a different value and must never merge with 1075.
        assert _tokens("1.075") == ["1.075"]
        assert _tokens("-2,500") == ["-2500", "2500"]

    def test_percent_marker(self) -> None:
        assert _tokens("12.5%") == ["12.5", "percent"]

    def test_ambiguous_grouping_preserved_verbatim(self) -> None:
        # Ambiguous separators are never reinterpreted as digits.
        assert _tokens("1,5") == ["1,5"]
        assert _tokens("12,34") == ["12,34"]
        assert _tokens("1,2345") == ["1,2345"]
        assert _tokens("1234,567") == ["1234,567"]

    def test_indian_grouping_normalised(self) -> None:
        assert _tokens("12,34,567") == ["1234567"]
        assert _tokens("1,075,000") == ["1075000"]
        assert _tokens("1,00,000") == ["100000"]

    def test_adjacent_numbers_never_merge(self) -> None:
        assert _tokens("1,075 2,000") == ["1075", "2000"]
        assert _tokens("1,075\n2,000") == ["1075", "2000"]
        assert _tokens("31 2025") == ["31", "2025"]
        assert _tokens("10 - 20") == ["10", "20"]
        assert _tokens("10 -20") == ["10", "-20", "20"]

    def test_financial_year_variants_share_tokens(self) -> None:
        canonical = {"fy2024-2025", "2024-2025"}
        for text in (
            "FY2024-25",
            "FY 2024-25",
            "FY 2024–25",
            "fy2024/25",
            "FY2024-2025",
        ):
            assert canonical <= set(_tokens(text)), text
        for text in ("2024-25", "2024–25", "2024/25"):
            assert "2024-2025" in _tokens(text), text
        fy_tokens = _tokens("FY2024")
        assert "fy2024" in fy_tokens
        assert "2024" in fy_tokens

    def test_fragmented_header_join_token(self) -> None:
        toks = _tokens("Y ear en d ed")
        assert "yearended" in toks
        assert "ear" in toks  # individuals are always preserved

    def test_non_string_and_blank_input(self) -> None:
        assert _tokens(123) == []  # type: ignore[arg-type]
        assert _tokens("   ") == []


class TestFuseRankings:
    def _docs(self, specs: list[tuple]) -> list[Document]:
        return [
            Document(page_content=t, metadata={"source": s, "page": p})
            for t, s, p in specs
        ]

    def test_rrf_orders_by_fused_score(self) -> None:
        docs = self._docs([("a", "f.pdf", 1), ("b", "f.pdf", 2), ("c", "f.pdf", 3)])
        res = vs_module._fuse_rankings([0, 1, 2], [(2, 9.0), (0, 8.0)], docs, 3)
        # 0: 1/61 + 1/62 ; 2: 1/63 + 1/61 ; 1: 1/62
        assert res == [0, 2, 1]

    def test_soft_page_cap_diversifies(self) -> None:
        docs = self._docs(
            [("a", "f.pdf", 10), ("b", "f.pdf", 10), ("c", "f.pdf", 10), ("d", "f.pdf", 11)]
        )
        res = vs_module._fuse_rankings([0, 1, 2, 3], [], docs, 3)
        assert res == [0, 1, 3]

    def test_page_cap_fill_back_preserves_context(self) -> None:
        docs = self._docs([("a", "f.pdf", 10), ("b", "f.pdf", 10), ("c", "f.pdf", 10)])
        res = vs_module._fuse_rankings([0, 1, 2], [], docs, 3)
        assert res == [0, 1, 2]

    def test_page_cap_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(vs_module, "MAX_CHUNKS_PER_PAGE", 0)
        docs = self._docs([("a", "f.pdf", 10), ("b", "f.pdf", 10), ("c", "f.pdf", 10)])
        res = vs_module._fuse_rankings([0, 1, 2], [], docs, 3)
        assert res == [0, 1, 2]

    def test_no_duplicate_indices_in_output(self) -> None:
        docs = self._docs([("a", "f.pdf", 1), ("b", "f.pdf", 2)])
        res = vs_module._fuse_rankings([0, 1], [(0, 5.0), (1, 4.0), (0, 3.0)], docs, 2)
        assert len(res) == len(set(res)) == 2


class TestHybridSearch:
    def test_sparse_match_rescues_exact_figure(self) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                ("unrelated alpha beta text", "f.pdf", 1),
                ("net profit was 1,075 units", "f.pdf", 2),
            ],
        )
        res = vs.search("what is 1,075?", k=2, method="hybrid")
        assert res[0].page_content.startswith("net profit")
        assert res[0].metadata == {"source": "f.pdf", "page": 2}

    def test_financial_year_variants_retrieve_same_document(self) -> None:
        vs = VectorStore()
        target = "Results for FY 2024–25 showed strong growth"
        _populate(
            vs,
            [
                ("unrelated narrative about the weather", "f.pdf", 4),
                (target, "f.pdf", 5),
            ],
        )
        for q in ("FY2024-25", "FY 2024-25", "FY 2024–25", "fy2024/25", "2024-25"):
            res = vs.search(q, k=1, method="hybrid")
            assert res[0].page_content == target, q

    def test_standalone_and_consolidated_both_retrieved(self) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                ("standalone balance sheet total 1075", "ar.pdf", 10),
                ("consolidated balance sheet total 1075", "ar.pdf", 11),
                ("unrelated filler text here", "ar.pdf", 12),
            ],
        )
        res = vs.search("1075", k=3, method="hybrid")
        pages = {d.metadata["page"] for d in res}
        assert {10, 11} <= pages

    def test_dense_mode_and_disabled_flag_preserve_baseline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                ("Operating risk summary.", "a.pdf", 1),
                ("Total revenue reached 500M.", "a.pdf", 2),
                ("Cash equivalents totaled 80M.", "a.pdf", 3),
            ],
        )
        dense = vs.search("What was total revenue?", k=2, method="dense")
        assert "revenue" in dense[0].page_content.lower()

        monkeypatch.setattr(vs_module, "HYBRID_RETRIEVAL", False)
        auto = vs.search("What was total revenue?", k=2, method="auto")
        assert [d.page_content for d in auto] == [
            d.page_content for d in dense
        ]

        monkeypatch.setattr(vs_module, "HYBRID_RETRIEVAL", True)
        hyb = vs.search("What was total revenue?", k=2, method="hybrid")
        assert len(hyb) == 2
        assert all(isinstance(d, Document) for d in hyb)

    def test_invalid_method_rejected(self) -> None:
        vs = VectorStore()
        _populate(vs, [("Revenue note.", "a.pdf", 1)])
        with pytest.raises(ValueError, match="method must be"):
            vs.search("revenue", method="bogus")  # type: ignore[arg-type]

    def test_bm25_failure_falls_back_to_dense(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [("Revenue note.", "a.pdf", 1), ("Risk note.", "b.pdf", 1)],
        )

        def _boom(self, _tokens, _n):
            raise ValueError("bm25 exploded")

        monkeypatch.setattr(vs_module._BM25Index, "search", _boom)
        res = vs.search("revenue", k=2, method="hybrid")
        assert len(res) == 2
        assert "revenue" in res[0].page_content.lower()

    def test_bm25_integrity_error_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vs = VectorStore()
        _populate(vs, [("Revenue note.", "a.pdf", 1)])

        def _bad(self):
            raise RuntimeError("corrupt bm25 state")

        monkeypatch.setattr(VectorStore, "_get_bm25", _bad)
        with pytest.raises(RuntimeError, match="corrupt bm25"):
            vs.search("revenue", method="hybrid")

    def test_zero_lexical_overlap_returns_dense_results(self) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                ("Revenue grew steadily.", "a.pdf", 1),
                ("Risk was noted.", "a.pdf", 2),
            ],
        )
        q = "xyzzy plugh"
        hyb = vs.search(q, k=2, method="hybrid")
        dense = vs.search(q, k=2, method="dense")
        assert [d.page_content for d in hyb] == [d.page_content for d in dense]

    def test_cache_reflects_add_and_remove(self) -> None:
        vs = VectorStore()
        vs.add_documents(
            [_make_doc("Revenue note alpha.", source="a.pdf", page=1)], HASH_A
        )
        vs.add_documents(
            [_make_doc("Risk note beta.", source="b.pdf", page=1)], HASH_B
        )
        r = vs.search("revenue", k=1, method="hybrid")
        assert "Revenue" in r[0].page_content

        vs.remove_document(HASH_A)
        r = vs.search("anything", k=1, method="hybrid")
        # Result must be the live document object, never a stale reference.
        assert r[0] is vs.documents[0]
        assert "Risk" in r[0].page_content

        vs.add_documents(
            [_make_doc("Revenue returns again.", source="c.pdf", page=1)], HASH_C
        )
        r = vs.search("revenue", k=1, method="hybrid")
        assert "Revenue returns" in r[0].page_content

    def test_hybrid_search_after_save_and_load(
        self, isolated_store_and_embeddings: Path
    ) -> None:
        vs = VectorStore()
        vs.add_documents(
            [_make_doc("Total revenue was 100M.", source="first.pdf", page=1)],
            HASH_A,
        )
        vs.save()

        reloaded = VectorStore()
        reloaded.load()
        res = reloaded.search("revenue 100", k=2, method="hybrid")
        assert res[0].metadata["source"] == "first.pdf"
        assert res[0].metadata["page"] == 1

    def test_hybrid_metadata_preserved(self) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                ("Revenue segment one.", "alpha.pdf", 3),
                ("Revenue segment two.", "beta.pdf", 7),
            ],
        )
        res = vs.search("revenue", k=2, method="hybrid")
        assert len(res) == 2
        for d in res:
            assert isinstance(d.metadata["source"], str)
            assert d.metadata["source"]
            assert isinstance(d.metadata["page"], int)
            assert d.metadata["page"] >= 1


def _query_tokens(text: str) -> list[str]:
    return vs_module._bm25_query_tokens(text)


class TestBM25QueryStopwords:
    def test_question_words_removed(self) -> None:
        toks = _query_tokens(
            "what does BRSR stand for in the uploaded annual report"
        )
        for word in ("what", "does", "stand", "for", "in", "the", "uploaded"):
            assert word not in toks
        # Domain terms survive — they carry the actual retrieval signal.
        assert "brsr" in toks
        assert "annual" in toks
        assert "report" in toks

    def test_stopword_only_query_falls_back(self) -> None:
        toks = _query_tokens("what is it")
        assert toks  # never returns an empty sparse query

    def test_numeric_and_fy_tokens_preserved(self) -> None:
        toks = _query_tokens("what was revenue in FY2024-25 of 1,075")
        assert "revenue" in toks
        assert "1075" in toks
        assert "fy2024-2025" in toks
        assert "2024-2025" in toks
        for word in ("what", "was", "in", "of"):
            assert word not in toks


class TestAcronymDefinitionDetection:
    def test_requires_definition_intent(self) -> None:
        assert vs_module._definition_query_acronyms("what was the revenue") == []
        assert vs_module._definition_query_acronyms(
            "BRSR core attributes report"
        ) == []
        assert vs_module._definition_query_acronyms(
            "total revenue for FY2024-25"
        ) == []

    def test_detects_explicit_and_implicit_acronyms(self) -> None:
        assert vs_module._definition_query_acronyms(
            "what does BRSR stand for"
        ) == ["BRSR"]
        assert vs_module._definition_query_acronyms(
            "what is the full form of brsr"
        ) == ["BRSR"]
        assert vs_module._definition_query_acronyms(
            "what does Brsr stand for"
        ) == ["BRSR"]
        assert vs_module._definition_query_acronyms("meaning of ESG") == ["ESG"]
        assert vs_module._definition_query_acronyms(
            "what is the abbreviation for TCS"
        ) == ["TCS"]

    def test_ordinary_words_never_become_acronyms(self) -> None:
        q = "what is the full form of revenue total company profit assets"
        assert vs_module._definition_query_acronyms(q) == []

    def test_definer_detection_forms(self) -> None:
        assert vs_module._defines_acronym(
            "The Business Responsibility and Sustainability Report (BRSR) "
            "framework",
            "BRSR",
        )
        assert vs_module._defines_acronym(
            "BRSR (Business Responsibility and Sustainability Reporting) "
            "is based",
            "BRSR",
        )
        # Bare mentions never qualify.
        assert not vs_module._defines_acronym(
            "BRSR Core attributes and assurance", "BRSR"
        )
        assert not vs_module._defines_acronym(
            "the brsr report section", "BRSR"
        )
        # The document-side check is case-sensitive: lowercase "(brsr)"
        # in prose is not an acronym definition.
        assert not vs_module._defines_acronym(
            "a lowercase (brsr) mention", "BRSR"
        )


class TestAcronymBoost:
    _BOILER = (
        "BRSR Core attributes assurance BRSR indicators BRSR report "
        "BRSR BRSR BRSR BRSR"
    )
    _DEFINITION = (
        "The Business Responsibility and Sustainability Report (BRSR) "
        "framework is based on national guidelines for responsible business"
    )

    def _store(self) -> VectorStore:
        vs = VectorStore()
        _populate(
            vs,
            [
                (self._BOILER, "ar.pdf", 168),
                (self._DEFINITION, "ar.pdf", 129),
                ("unrelated narrative about agriculture and weather",
                 "ar.pdf", 200),
            ],
        )
        return vs

    def test_definition_chunk_outranks_mention_pages(self) -> None:
        vs = self._store()
        for query in (
            "what does BRSR stand for in the annual report",
            "what does brsr stand for in the annual report",
        ):
            res = vs.search(query, k=1, method="hybrid")
            assert "Business Responsibility" in res[0].page_content, query
            # Deterministic across repeated calls.
            res2 = vs.search(query, k=1, method="hybrid")
            assert res2[0].page_content == res[0].page_content

    def test_no_boost_without_definition_intent(self) -> None:
        vs = self._store()
        res = vs.search("BRSR core attributes report", k=1, method="hybrid")
        assert "Business Responsibility" not in res[0].page_content

    def test_boost_disabled_by_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs_module, "ACRONYM_DEFINITION_BOOST", False)
        vs = self._store()
        res = vs.search(
            "what does BRSR stand for in the annual report",
            k=1,
            method="hybrid",
        )
        assert "Business Responsibility" not in res[0].page_content

    def test_common_word_in_parentheses_cannot_boost(self) -> None:
        # Even a literal "(REVENUE)" in a document cannot trigger the
        # boost — "revenue" is filtered out as an acronym candidate.
        vs = VectorStore()
        _populate(
            vs,
            [
                ("total (REVENUE) for the year was strong", "f.pdf", 1),
                ("The report covers revenue and profit", "f.pdf", 2),
            ],
        )
        assert vs_module._definition_query_acronyms(
            "what is the full form of revenue"
        ) == []
        res = vs.search(
            "what is the full form of revenue", k=1, method="hybrid"
        )
        assert len(res) == 1

    def test_extra_ranked_is_bounded_additive_and_deterministic(self) -> None:
        docs = [
            Document(page_content="a", metadata={"source": "f.pdf", "page": 1}),
            Document(page_content="b", metadata={"source": "f.pdf", "page": 2}),
        ]
        # Doc 1 appears only via the extra ranking: it gains exactly one
        # bounded RRF contribution and cannot outrank doc 0's double signal.
        res = vs_module._fuse_rankings(
            [0], [(0, 1.0)], docs, 2, extra_ranked=[1]
        )
        assert res == [0, 1]
        assert vs_module._fuse_rankings(
            [0], [(0, 1.0)], docs, 2, extra_ranked=[1]
        ) == res
        # None preserves the exact pre-change behaviour.
        assert vs_module._fuse_rankings([0], [(0, 1.0)], docs, 2) == [0]

    def test_stopword_filter_disabled_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(vs_module, "BM25_STOPWORD_FILTER", False)
        vs = self._store()
        res = vs.search(
            "what does BRSR stand for in the annual report",
            k=1,
            method="hybrid",
        )
        assert len(res) == 1


class TestSpacedNumberNormalization:
    def test_spaced_grouped_numbers_canonicalised(self) -> None:
        assert "48057" in _tokens("48 , 057")
        assert "48057" in _tokens("48, 057")
        assert "48057" in _tokens("48 ,057")
        assert "48057" in _tokens("48 , 057 ")
        assert "1234567" in _tokens("12 , 34 , 567")

    def test_spaced_signed_and_percent(self) -> None:
        toks = _tokens("(48 , 057)")
        assert "-48057" in toks and "48057" in toks
        assert "percent" in _tokens("48 , 057%")
        assert "48057" in _tokens("48 , 057%")

    def test_ambiguous_spaced_grouping_never_merges(self) -> None:
        # Short tails are ambiguous: the parts must remain separate numbers.
        assert "1" in _tokens("1 , 5")
        assert "5" in _tokens("1 , 5")
        assert "10" in _tokens("10 , 20")
        assert "20" in _tokens("10 , 20")

    def test_adjacent_spaced_numbers_stay_distinct(self) -> None:
        toks = _tokens("10 , 200 30 , 400")
        assert "10200" in toks
        assert "30400" in toks

    def test_malformed_decimals_and_grouping_unchanged(self) -> None:
        assert "3.14.15" in _tokens("3.14.15")
        assert "1234,567" in _tokens("1234,567")
        assert _tokens("12,34,567") == ["1234567"]
        assert _tokens("1,5") == ["1,5"]

    def test_flag_disabled_preserves_old_behaviour(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs_module, "SPACED_NUMBER_NORM", False)
        assert "48057" not in _tokens("48 , 057")


class TestContextualBM25Tokens:
    def _index(self, docs: list[Document]):
        return vs_module._BM25Index(docs, vs_module.BM25_K1, vs_module.BM25_B)

    def test_same_page_neighbour_enrichment(self) -> None:
        docs = [
            _make_doc("Standalone Consolidated FY 2024-25 column headers",
                      source="ar.pdf", page=69),
            _make_doc("Profit for the year shareholders figures",
                      source="ar.pdf", page=69),
            _make_doc("unrelated other page content",
                      source="ar.pdf", page=70),
        ]
        idx = self._index(docs)
        hits = {i for i, _ in idx.search(["standalone"], 10)}
        # The row chunk (idx 1) inherits "standalone" from its same-page
        # header neighbour; the other-page chunk never does.
        assert hits == {0, 1}

    def test_no_cross_page_or_source_leak(self) -> None:
        docs = [
            _make_doc("standalone header only", source="a.pdf", page=1),
            _make_doc("profit rows", source="b.pdf", page=1),  # same page no., different file
            _make_doc("profit rows two", source="a.pdf", page=2),  # same file, next page
        ]
        idx = self._index(docs)
        hits = {i for i, _ in idx.search(["standalone"], 10)}
        assert hits == {0}

    def test_flag_disabled_uses_own_tokens_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs_module, "BM25_CONTEXTUAL_TOKENS", False)
        docs = [
            _make_doc("Standalone Consolidated headers",
                      source="ar.pdf", page=69),
            _make_doc("Profit for the year shareholders",
                      source="ar.pdf", page=69),
        ]
        idx = self._index(docs)
        hits = {i for i, _ in idx.search(["standalone"], 10)}
        assert hits == {0}


class TestPageContextPromotion:
    def _docs(self, specs: list[tuple]) -> list[Document]:
        return [
            Document(page_content=t, metadata={"source": s, "page": p})
            for t, s, p in specs
        ]

    def test_promotes_pool_member_siblings(self) -> None:
        docs = self._docs([
            ("header", "f.pdf", 1),
            ("rows", "f.pdf", 1),
            ("other page", "f.pdf", 2),
        ])
        # fused order: 0 first, 2 second, 1 (sibling) third. Promotion is
        # bidirectional: doc 1 is itself a top-M member, so its same-page
        # neighbour doc 0 is promoted as well.
        promoted = vs_module._page_context_rank([0, 2, 1], docs, 10)
        assert promoted == [0, 1]

    def test_different_page_and_non_pool_never_promoted(self) -> None:
        docs = self._docs([
            ("a", "f.pdf", 1),
            ("b", "g.pdf", 1),   # different source, index-adjacent
            ("c", "f.pdf", 2),   # same source, different page
            ("d", "f.pdf", 1),   # same page but NOT in fused pool
        ])
        promoted = vs_module._page_context_rank([0, 1, 2], docs, 10)
        assert promoted == []

    def test_top_m_limits_promotion(self) -> None:
        docs = self._docs([
            ("a", "f.pdf", 1),
            ("b", "f.pdf", 1),
            ("c", "f.pdf", 2),
        ])
        # Only the first fused member's neighbourhood is considered.
        promoted = vs_module._page_context_rank([2, 0, 1], docs, 1)
        assert promoted == []
        promoted = vs_module._page_context_rank([0, 2, 1], docs, 1)
        assert promoted == [1]

    def test_promotion_is_deterministic(self) -> None:
        docs = self._docs([
            ("a", "f.pdf", 1), ("b", "f.pdf", 1), ("c", "f.pdf", 1),
            ("d", "f.pdf", 2),
        ])
        order = [0, 3, 1, 2]
        assert vs_module._page_context_rank(order, docs, 10) == \
            vs_module._page_context_rank(order, docs, 10)

    def test_hybrid_search_invokes_promotion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []
        real = vs_module._page_context_rank

        def _spy(order, documents, top_m):
            calls.append(top_m)
            return real(order, documents, top_m)

        monkeypatch.setattr(vs_module, "_page_context_rank", _spy)
        vs = VectorStore()
        _populate(vs, [("Revenue note.", "a.pdf", 1)])
        vs.search("revenue", k=1, method="hybrid")
        assert calls == [vs_module.PAGE_CONTEXT_TOP_M]

    def test_promotion_disabled_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs_module, "PAGE_CONTEXT_PROMOTION", False)
        vs = VectorStore()
        _populate(vs, [("Revenue note.", "a.pdf", 1)])
        res = vs.search("revenue", k=1, method="hybrid")
        assert len(res) == 1


class TestPATRetrievalRegression:
    def test_split_pat_table_header_and_rows_retrieved(self) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                (
                    "TCS Standalone Consolidated FY 2024-25 FY 2023-24 "
                    "Revenue from operations profit tax PAT",
                    "ar.pdf",
                    69,
                ),
                (
                    "Profit for the year Attributable to Shareholders of "
                    "the Company Non-controlling interests 48 , 057 43 , 559 "
                    "48 , 797 46 , 099",
                    "ar.pdf",
                    69,
                ),
                ("dividend buyback shareholder payout surplus", "ar.pdf", 70),
                ("unrelated alpha beta gamma narrative", "ar.pdf", 71),
                ("market outlook strategy initiative text", "ar.pdf", 72),
            ],
        )
        res = vs.search(
            "what was TCS standalone profit after tax PAT for FY 2024-25 "
            "and FY 2023-24 consolidated",
            k=3,
            method="hybrid",
        )
        texts = [d.page_content for d in res]
        assert any("Profit for the year" in t for t in texts)
        assert any("Standalone" in t for t in texts)

    def test_spaced_figures_match_plain_numeric_query(self) -> None:
        vs = VectorStore()
        _populate(
            vs,
            [
                ("net profit was 48 , 057 units this year", "f.pdf", 1),
                ("unrelated filler narrative text", "f.pdf", 2),
            ],
        )
        res = vs.search("what was 48057?", k=1, method="hybrid")
        assert "48 , 057" in res[0].page_content


class TestQueryAcronymExpansion:
    _PAT_QUERY = (
        "What was TCS's standalone PAT for FY 2024-25 and FY 2023-24, "
        "and what was its consolidated PAT for both years separately?"
    )

    def test_pat_expansion_adds_literal_terms(self) -> None:
        toks = _query_tokens(self._PAT_QUERY)
        assert "pat" in toks
        assert "profit" in toks
        assert "after" in toks
        assert "tax" in toks

    def test_original_acronym_token_preserved(self) -> None:
        toks = _query_tokens("what was PAT last year")
        assert toks.count("pat") >= 1
        assert "profit" in toks and "after" in toks and "tax" in toks

    def test_flag_disabled_restores_previous_behaviour(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs_module, "QUERY_ACRONYM_EXPANSIONS", False)
        toks = _query_tokens(self._PAT_QUERY)
        assert "pat" in toks
        for extra in ("profit", "after", "tax"):
            assert extra not in toks

    def test_no_partial_word_expansion(self) -> None:
        for text in ("patent", "patronize", "sympathy", "patfor"):
            toks = _query_tokens(text)
            for extra in ("profit", "after", "tax"):
                assert extra not in toks, text

    def test_expansion_is_deterministic_and_deduplicated(self) -> None:
        toks = _query_tokens("PAT PAT PAT profit")
        assert toks.count("profit") == 1
        assert _query_tokens("PAT") == _query_tokens("PAT")

    def test_exact_failing_pat_query_retrieves_table_chunks(self) -> None:
        """Regression: the app's PAT phrasing must surface split table
        chunks whose own text never contains the literal 'PAT'."""
        vs = VectorStore()
        _populate(
            vs,
            [
                (
                    "Standalone Consolidated FY 2024-25 FY 2023-24 "
                    "Revenue from operations expenses",
                    "ar.pdf",
                    69,
                ),
                (
                    "Profit for the year Attributable to Shareholders of "
                    "the Company Non-controlling interests tax expense "
                    "48 , 057 43 , 559",
                    "ar.pdf",
                    69,
                ),
                ("PAT PAT PAT repeated abbreviation noise", "b.pdf", 5),
                ("unrelated alpha beta gamma", "c.pdf", 1),
            ],
        )
        res = vs.search(self._PAT_QUERY, k=2, method="hybrid")
        texts = [d.page_content for d in res]
        assert any("Profit for the year" in t for t in texts)
        assert any("Standalone" in t for t in texts)

    def test_acronym_definition_boost_still_works(self) -> None:
        """Expansion must not disturb definition-question detection."""
        assert vs_module._definition_query_acronyms(
            "what does PAT stand for"
        ) == ["PAT"]
        vs = VectorStore()
        _populate(
            vs,
            [
                ("Profit after tax (PAT) attributable to shareholders",
                 "f.pdf", 1),
                ("unrelated filler about the weather", "f.pdf", 2),
            ],
        )
        res = vs.search("what does PAT stand for", k=1, method="hybrid")
        assert "Profit after tax" in res[0].page_content


class TestFYShorthandExpansion:
    """Query-side normalisation of two-digit FY ranges (FY24-25)."""

    def test_fy24_25_normalises_to_canonical_tokens(self) -> None:
        toks = _query_tokens("PAT for FY24-25")
        assert "fy2024-2025" in toks
        assert "2024-2025" in toks
        # The shorthand must not leak its noise fragments.
        assert "patfy" not in toks

    def test_fy23_24_normalises(self) -> None:
        toks = _query_tokens("FY23-24 results")
        assert "fy2023-2024" in toks
        assert "2023-2024" in toks

    def test_spaced_and_en_dash_variants(self) -> None:
        for text in ("FY 24-25", "FY24–25", "fy 24 - 25", "FY24/25"):
            toks = _query_tokens(text)
            assert "fy2024-2025" in toks, text
            assert "2024-2025" in toks, text

    def test_four_digit_year_already_normalised(self) -> None:
        toks = _query_tokens("FY2024-25")
        assert "fy2024-2025" in toks
        assert "2024-2025" in toks
        # Expansion must not double-rewrite or corrupt the span.
        assert toks.count("fy2024-2025") == 1

    def test_unrelated_numbers_and_ranges_untouched(self) -> None:
        # Bare two-digit ranges without FY are not financial years.
        toks = _query_tokens("pages 24-25 of the deck")
        assert "fy2024-2025" not in toks
        assert "2024-2025" not in toks
        # Four-digit calendar ranges keep their own canonical tokens.
        toks = _query_tokens("revenue grew 2023-2024 to 2025")
        assert "fy2023-2024" not in toks
        assert "2023-2024" in toks

    def test_pat_expansion_still_applies_with_shorthand(self) -> None:
        toks = _query_tokens(
            "What was TCS's standalone PAT FY24-25 and FY23-24?"
        )
        assert "pat" in toks
        for term in ("profit", "after", "tax"):
            assert term in toks
        assert "fy2024-2025" in toks
        assert "fy2023-2024" in toks

    def test_flag_disabled_preserves_previous_behaviour(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vs_module, "FY_SHORTHAND_EXPANSION", False)
        toks = _query_tokens("PAT FY24-25")
        assert "fy2024-2025" not in toks
        # Old tokenisation: fy + bare digits, exactly as before.
        assert "fy" in toks
        assert "24" in toks
