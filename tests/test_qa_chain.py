"""Unit tests for src.qa_chain.QAChain with mocked Groq responses."""

from types import SimpleNamespace

import pytest
from groq import APIConnectionError, APIStatusError, AuthenticationError
from langchain_core.documents import Document

from src import qa_chain as qa_module
from src.config import GROQ_MODEL
from src.qa_chain import FALLBACK_PHRASE, QAChain
from src.vector_store import VectorStore


class _FakeCompletions:
    """Stub for client.chat.completions."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeGroqClient:
    """Stub for groq.Groq."""

    def __init__(self, api_key: str, handler) -> None:
        self.api_key = api_key
        self.completions = _FakeCompletions(handler)
        self.chat = SimpleNamespace(completions=self.completions)


def _make_completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_exception(exc_cls, message: str, **attrs):
    """Instantiate a Groq SDK exception without depending on httpx internals."""
    exc = Exception.__new__(exc_cls)
    exc.args = (message,)
    for key, value in attrs.items():
        setattr(exc, key, value)
    return exc


@pytest.fixture(autouse=True)
def block_real_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading real credentials or constructing real Groq clients."""
    monkeypatch.setattr(qa_module, "GROQ_API_KEY", "fake-unit-test-key")

    def _forbidden(**_kwargs):
        raise AssertionError("Real Groq client must not be instantiated in tests.")

    monkeypatch.setattr(qa_module, "Groq", _forbidden)


def _install_fake_groq(monkeypatch: pytest.MonkeyPatch, handler) -> list[_FakeGroqClient]:
    clients: list[_FakeGroqClient] = []

    def _factory(api_key: str) -> _FakeGroqClient:
        client = _FakeGroqClient(api_key=api_key, handler=handler)
        clients.append(client)
        return client

    monkeypatch.setattr(qa_module, "Groq", _factory)
    return clients


def _make_store_with_docs(
    monkeypatch: pytest.MonkeyPatch, docs: list
) -> VectorStore:
    store = VectorStore()
    monkeypatch.setattr(store, "search", lambda _question, k=4: docs)
    return store


def test_init_rejects_non_vector_store() -> None:
    with pytest.raises(TypeError, match="must be a VectorStore instance"):
        QAChain("not a vector store")  # type: ignore[arg-type]


def test_grounded_answer_and_source_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_text = "Operating margin details: " + ("X" * 350)
    docs = [
        Document(page_content=long_text, metadata={"source": "annual.pdf", "page": 2}),
        Document(
            page_content="Second chunk from the same page.",
            metadata={"source": "annual.pdf", "page": 2},
        ),
        Document(
            page_content="Operating margin was 22%.",
            metadata={"source": "summary.pdf", "page": 5},
        ),
    ]
    store = _make_store_with_docs(monkeypatch, docs)
    clients = _install_fake_groq(
        monkeypatch,
        lambda **_kwargs: _make_completion("Operating margin was 22%."),
    )

    chain = QAChain(store)
    result = chain.answer("What was the operating margin?")

    assert result["answer"] == "Operating margin was 22%."
    assert result["is_fallback"] is False
    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "annual.pdf"
    assert result["sources"][0]["page"] == 2
    assert result["sources"][0]["excerpt"].endswith("…")
    assert len(result["sources"][0]["excerpt"]) <= 301
    assert result["sources"][1] == {
        "source": "summary.pdf",
        "page": 5,
        "excerpt": "Operating margin was 22%.",
    }

    assert len(clients) == 1
    sent = clients[0].completions.calls[0]
    assert sent["model"] == GROQ_MODEL
    assert sent["temperature"] == 0.0
    assert sent["max_tokens"] == 1024
    assert FALLBACK_PHRASE in sent["messages"][0]["content"]
    assert "Operating margin was 22%." in sent["messages"][1]["content"]
    assert "What was the operating margin?" in sent["messages"][1]["content"]


@pytest.mark.parametrize(
    "reply_text",
    [
        FALLBACK_PHRASE,
        f"  {FALLBACK_PHRASE.rstrip('.').lower()}  ",
    ],
)
def test_fallback_phrase_sets_flag_and_clears_sources(
    monkeypatch: pytest.MonkeyPatch, reply_text: str
) -> None:
    docs = [Document(page_content="Unrelated note.", metadata={"source": "a.pdf", "page": 1})]
    store = _make_store_with_docs(monkeypatch, docs)
    _install_fake_groq(monkeypatch, lambda **_kwargs: _make_completion(reply_text))

    result = QAChain(store).answer("What was the CEO bonus?")

    assert result["is_fallback"] is True
    assert result["sources"] == []
    assert result["answer"] == reply_text.strip()


def test_empty_retrieval_returns_fallback_without_calling_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store_with_docs(monkeypatch, [])

    result = QAChain(store).answer("Any revenue?")

    assert result == {
        "answer": FALLBACK_PHRASE,
        "sources": [],
        "is_fallback": True,
    }


def test_missing_api_key_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = [Document(page_content="Revenue was 100M.", metadata={"source": "a.pdf", "page": 1})]
    store = _make_store_with_docs(monkeypatch, docs)
    monkeypatch.setattr(qa_module, "GROQ_API_KEY", "")

    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        QAChain(store).answer("What was revenue?")


@pytest.mark.parametrize(
    ("question", "k", "expected_exc"),
    [
        (123, 4, TypeError),
        ("", 4, ValueError),
        ("   \t  ", 4, ValueError),
        ("Valid?", "4", TypeError),
        ("Valid?", True, TypeError),
        ("Valid?", 0, ValueError),
        ("Valid?", -2, ValueError),
    ],
)
def test_invalid_question_and_k_inputs(
    monkeypatch: pytest.MonkeyPatch, question, k, expected_exc
) -> None:
    store = _make_store_with_docs(monkeypatch, [])

    with pytest.raises(expected_exc):
        QAChain(store).answer(question, k=k)


def test_vector_store_search_value_error_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = VectorStore()

    def _empty_search(_question: str, k: int = 4):
        raise ValueError("The vector store is empty. Add documents first.")

    monkeypatch.setattr(store, "search", _empty_search)

    with pytest.raises(ValueError, match="Document retrieval failed"):
        QAChain(store).answer("What was revenue?")


@pytest.mark.parametrize(
    "bad_doc",
    [
        "not a document",
        Document(page_content="   ", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Valid text.", metadata={"page": 1}),
        Document(page_content="Valid text.", metadata={"source": "   ", "page": 1}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": 0}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": True}),
        Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": "2"}),
    ],
)
def test_invalid_retrieved_documents_rejected(
    monkeypatch: pytest.MonkeyPatch, bad_doc
) -> None:
    store = _make_store_with_docs(monkeypatch, [bad_doc])

    with pytest.raises(ValueError):
        QAChain(store).answer("What was revenue?")


@pytest.mark.parametrize(
    ("exc", "expected_match"),
    [
        (_make_exception(AuthenticationError, "bad key"), "authentication failed"),
        (_make_exception(APIConnectionError, "offline"), "Could not connect"),
        (
            _make_exception(APIStatusError, "rate limited", status_code=429),
            "HTTP 429",
        ),
        (KeyError("unexpected"), "KeyError"),
    ],
)
def test_groq_errors_wrapped_as_runtime_error(
    monkeypatch: pytest.MonkeyPatch, exc: Exception, expected_match: str
) -> None:
    docs = [Document(page_content="Revenue was 100M.", metadata={"source": "a.pdf", "page": 1})]
    store = _make_store_with_docs(monkeypatch, docs)

    def _raise(**_kwargs):
        raise exc

    _install_fake_groq(monkeypatch, _raise)

    with pytest.raises(RuntimeError, match=expected_match) as exc_info:
        QAChain(store).answer("What was revenue?")
    assert "fake-unit-test-key" not in str(exc_info.value)


@pytest.mark.parametrize("empty_content", ["", "   ", None])
def test_empty_groq_response_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch, empty_content
) -> None:
    docs = [Document(page_content="Revenue was 100M.", metadata={"source": "a.pdf", "page": 1})]
    store = _make_store_with_docs(monkeypatch, docs)
    _install_fake_groq(monkeypatch, lambda **_kwargs: _make_completion(empty_content))

    with pytest.raises(RuntimeError, match="empty response"):
        QAChain(store).answer("What was revenue?")


def test_groq_client_is_reused_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = [Document(page_content="Revenue was 100M.", metadata={"source": "a.pdf", "page": 1})]
    store = _make_store_with_docs(monkeypatch, docs)
    clients = _install_fake_groq(
        monkeypatch,
        lambda **_kwargs: _make_completion("Revenue was 100M."),
    )

    chain = QAChain(store)
    chain.answer("First question?")
    chain.answer("Second question?")

    assert len(clients) == 1
    assert len(clients[0].completions.calls) == 2


# ---------------------------------------------------------------------------
# Citation excerpt quality (answer-aware selection + conservative pruning)
# ---------------------------------------------------------------------------

_PAT_Q = (
    "What was TCS's standalone PAT for FY 2024-25 and FY 2023-24, "
    "and what was its consolidated PAT for both years separately?"
)
_PAT_A = (
    "Standalone PAT was 48,057 crore (FY2025) and 43,559 crore (FY2024). "
    "Consolidated PAT was 48,797 crore and 46,099 crore."
)
_PAT_HEADER = (
    "Board’s Report\nTo the Members,\n"
    "Standalone Consolidated FY 2024-25 FY 2023-24\n"
    "Revenue from operations"
)
_PAT_ROWS = (
    "Expen s es\n"
    "Operating expenditure 1 , 56 , 924\n"
    "Profit for the year 48 , 057 43 , 559 48 , 797 46 , 099\n"
    "Attributable to Shareholders of the Company "
    "48 , 057 43 , 559 48 , 553 45 , 908\n"
    "Non-controlling interests NA NA 244 191"
)


def _src(docs, q=_PAT_Q, a=_PAT_A):
    return QAChain._build_sources(docs, question=q, answer=a)


def test_figure_chunk_selected_over_boilerplate() -> None:
    docs = [
        Document(_PAT_HEADER, metadata={"source": "ar.pdf", "page": 69}),
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
    ]
    sources = _src(docs)
    assert len(sources) == 1
    assert sources[0]["source"] == "ar.pdf"
    assert sources[0]["page"] == 69
    assert "Profit for the year" in sources[0]["excerpt"]
    assert "Board’s Report" not in sources[0]["excerpt"]


def test_spaced_number_matches_canonical_answer_figure() -> None:
    docs = [
        Document(
            "Profit for the year 48 , 057 43 , 559",
            metadata={"source": "ar.pdf", "page": 69},
        ),
    ]
    sources = _src(docs)
    assert len(sources) == 1
    assert "48 , 057" in sources[0]["excerpt"]


def test_excerpt_is_verbatim_window_around_evidence() -> None:
    docs = [Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69})]
    excerpt = _src(docs)[0]["excerpt"]
    assert len(excerpt) <= 301
    # Every non-ellipsis line must come verbatim from the chunk.
    for line in excerpt.replace("…", "").split("\n"):
        line = line.strip()
        if line:
            assert line in _PAT_ROWS
    assert "Profit for the year" in excerpt
    assert "Non-controlling interests" in excerpt


def test_one_citation_per_source_page() -> None:
    docs = [
        Document(_PAT_HEADER, metadata={"source": "ar.pdf", "page": 69}),
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document("more rows 48 , 057", metadata={"source": "ar.pdf", "page": 69}),
        Document("other page", metadata={"source": "ar.pdf", "page": 70}),
    ]
    sources = _src(docs)
    pages = [(s["source"], s["page"]) for s in sources]
    assert len(pages) == len(set(pages))
    assert ("ar.pdf", 69) in pages


def test_zero_overlap_citation_pruned() -> None:
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(
            "October 10, 2019 unclaimed dividend dates February 8, 2030",
            metadata={"source": "ar.pdf", "page": 113},
        ),
    ]
    sources = _src(docs)
    assert len(sources) == 1
    assert sources[0]["page"] == 69


def test_textual_overlap_citation_preserved() -> None:
    # No figures, but shares distinctive terms with the answer. The related
    # page lives in a DIFFERENT source document, so the per-source
    # related-citation pruning does not apply to it.
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(
            "Consolidated profit attributable to shareholders discussion",
            metadata={"source": "notes.pdf", "page": 200},
        ),
    ]
    sources = _src(docs)
    pages = {(s["source"], s["page"]) for s in sources}
    assert ("notes.pdf", 200) in pages


def test_generic_year_tokens_do_not_count_as_evidence() -> None:
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(
            "2024-25 annual report year company total statement",
            metadata={"source": "ar.pdf", "page": 300},
        ),
    ]
    sources = _src(docs)
    assert all(s["page"] != 300 for s in sources)


def test_prune_flag_disabled_keeps_all_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qa_module, "PRUNE_UNMATCHED_CITATIONS", False)
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(
            "October 10, 2019 unclaimed dividend dates",
            metadata={"source": "ar.pdf", "page": 113},
        ),
    ]
    sources = _src(docs)
    assert len(sources) == 2


def test_no_evidence_falls_back_to_leading_excerpt() -> None:
    long_boiler = "Introduction paragraph. " + ("filler " * 60)
    docs = [Document(long_boiler, metadata={"source": "a.pdf", "page": 1})]
    # Called without question/answer -> legacy behaviour preserved.
    sources = QAChain._build_sources(docs)
    assert sources[0]["excerpt"].startswith("Introduction paragraph.")
    assert len(sources[0]["excerpt"]) <= 301


def test_fallback_still_returns_empty_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = [Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69})]
    store = _make_store_with_docs(monkeypatch, docs)
    _install_fake_groq(
        monkeypatch, lambda **_kwargs: _make_completion(FALLBACK_PHRASE)
    )
    result = QAChain(store).answer(_PAT_Q)
    assert result["is_fallback"] is True
    assert result["sources"] == []


# ---------------------------------------------------------------------------
# Two-tier citation relevance (direct vs related evidence)
# ---------------------------------------------------------------------------

_P59_CHUNK = (
    "TCS pursuant to Section 2(76) of the Act and Regulation 2(1)(zb) "
    "of the SEBI Listing Regulations."
)
_P88_CHUNK = (
    "The following table gives an overview of the consolidated financial "
    "results of the Company:\n(₹ crore)\n"
    "Profit after tax attributable to shareholders of the Company "
    "48 , 553 19.0 4. 2 46 , 58 5 19.3"
)


def test_single_company_name_match_is_pruned() -> None:
    """p59-style: only 'TCS' overlaps -> below threshold -> pruned."""
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(_P59_CHUNK, metadata={"source": "ar.pdf", "page": 59}),
    ]
    sources = _src(docs)
    assert all(s["page"] != 59 for s in sources)
    assert any(s["page"] == 69 for s in sources)


def test_figure_bearing_citation_is_direct_and_retained() -> None:
    docs = [Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69})]
    sources = _src(docs)
    assert len(sources) == 1
    assert sources[0]["page"] == 69


def test_related_measure_pruned_when_direct_exists_same_source() -> None:
    """p88-style: related PAT measure, same document as direct p69."""
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(_P88_CHUNK, metadata={"source": "ar.pdf", "page": 88}),
    ]
    sources = _src(docs)
    assert all(s["page"] != 88 for s in sources)
    assert any(s["page"] == 69 for s in sources)


def test_related_citation_retained_when_no_direct_exists() -> None:
    """A source with only related citations keeps them all."""
    docs = [
        Document(_P88_CHUNK, metadata={"source": "notes.pdf", "page": 88}),
        Document(
            "standalone profit discussion",
            metadata={"source": "notes.pdf", "page": 90}),
    ]
    sources = _src(docs)
    pages = {s["page"] for s in sources}
    assert 88 in pages or 90 in pages


def test_qualitative_question_keeps_non_figure_citations() -> None:
    """No figures in Q&A -> meaningful textual citations are preserved."""
    q = "What are the key risks mentioned for the company?"
    a = "The report discusses liquidity, currency and demand risks."
    docs = [
        Document(
            "Liquidity and currency risk discussion for the company",
            metadata={"source": "r.pdf", "page": 10},
        ),
        Document(
            "Demand risk and competitive environment overview",
            metadata={"source": "r.pdf", "page": 11},
        ),
    ]
    sources = QAChain._build_sources(docs, question=q, answer=a)
    assert len(sources) >= 1


def test_acronym_expansion_terms_alone_not_direct() -> None:
    """profit/after/tax injected by PAT expansion are not direct anchors."""
    # Question literally contains none of profit/after/tax.
    anchors = qa_module._question_anchor_terms(_PAT_Q)
    for term in ("profit", "after", "tax"):
        assert term not in anchors


def test_tokenizer_artifacts_not_direct_anchors() -> None:
    """Joined letter-spaced fragments never appear as literal words."""
    anchors = qa_module._question_anchor_terms(_PAT_Q)
    for artifact in ("patfor", "wastcss", "forthe"):
        assert artifact not in anchors


def test_direct_anchor_requires_literal_question_term() -> None:
    """A distinctive typed term does become an anchor."""
    q = "What was the dividend payout ratio for shareholders?"
    anchors = qa_module._question_anchor_terms(q)
    # Generic fiscal vocabulary never anchors; distinctive typed terms do.
    assert "dividend" not in anchors
    assert "ratio" not in anchors
    assert "payout" in anchors


def test_min_threshold_disabled_keeps_weak_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With pruning off, even zero-overlap citations are retained."""
    monkeypatch.setattr(qa_module, "PRUNE_UNMATCHED_CITATIONS", False)
    docs = [
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
        Document(_P59_CHUNK, metadata={"source": "ar.pdf", "page": 59}),
    ]
    sources = _src(docs)
    assert len(sources) == 2


def test_structural_adverbs_cannot_anchor_direct_evidence() -> None:
    """'separately' and similar formatting adverbs are never anchors."""
    for word in ("separately", "respectively", "following", "above", "below"):
        q = f"What was the PAT {word} for the company?"
        assert word not in qa_module._question_anchor_terms(q)
    # The PAT question's only former anchor is now gone entirely.
    assert "separately" not in qa_module._question_anchor_terms(_PAT_Q)


# ---------------------------------------------------------------------------
# Same-page header context enrichment (_build_context / _page_header_excerpt)
# ---------------------------------------------------------------------------


def _store_with_indexed_docs(docs: list) -> VectorStore:
    """VectorStore whose ``documents`` mirrors the chunks on the page."""
    store = VectorStore()
    store.documents = list(docs)
    return store


def _page69_docs() -> list[Document]:
    """Page-69-style split: header chunk first, PAT figure chunk second."""
    return [
        Document(_PAT_HEADER, metadata={"source": "ar.pdf", "page": 69}),
        Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69}),
    ]


def test_continuation_chunk_receives_page_header_context() -> None:
    """A non-first chunk of a page gets the first chunk's leading excerpt."""
    header_doc, rows_doc = _page69_docs()
    chain = QAChain(_store_with_indexed_docs([header_doc, rows_doc]))

    context = chain._build_context([rows_doc])

    assert "Page header context:" in context
    assert "Standalone Consolidated" in context
    assert _PAT_ROWS.split("\n")[0] in context  # figure chunk still present
    # The header excerpt precedes the chunk body inside the same block.
    assert context.index("Page header context:") < context.index("Expen s es")


def test_first_chunk_gets_no_header_context() -> None:
    """The page-leading chunk already contains the header — no prepend."""
    header_doc, rows_doc = _page69_docs()
    chain = QAChain(_store_with_indexed_docs([header_doc, rows_doc]))

    context = chain._build_context([header_doc])

    assert "Page header context:" not in context
    assert "Standalone Consolidated" in context


def test_header_context_deduplicated_per_page() -> None:
    """Two continuation chunks on the same page share one header block."""
    header_doc = Document(_PAT_HEADER, metadata={"source": "ar.pdf", "page": 69})
    rows_a = Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69})
    rows_b = Document(
        "Closing balance of retained earnings 73,380 55,173",
        metadata={"source": "ar.pdf", "page": 69},
    )
    chain = QAChain(_store_with_indexed_docs([header_doc, rows_a, rows_b]))

    context = chain._build_context([rows_a, rows_b])

    assert context.count("Page header context:") == 1


def test_header_context_isolated_per_source_and_page() -> None:
    """Headers never leak across pages or documents."""
    header69 = Document(_PAT_HEADER, metadata={"source": "ar.pdf", "page": 69})
    rows69 = Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 69})
    other_page = Document(
        "Unrelated page text.", metadata={"source": "ar.pdf", "page": 70}
    )
    other_doc = Document(
        "Different file text.", metadata={"source": "other.pdf", "page": 69}
    )
    chain = QAChain(
        _store_with_indexed_docs([header69, rows69, other_page, other_doc])
    )

    context = chain._build_context([rows69, other_page, other_doc])

    # Only the ar.pdf/page-69 continuation receives a header.
    assert context.count("Page header context:") == 1
    blocks = context.split("\n\n")
    ar69 = [b for b in blocks if "Page: 69" in b and "ar.pdf" in b]
    assert "Standalone Consolidated" in ar69[0]
    assert "Unrelated page text." in context
    assert "Different file text." in context


def test_single_chunk_page_gets_no_header() -> None:
    """A page with only one chunk has nothing to prepend."""
    only = Document(_PAT_ROWS, metadata={"source": "ar.pdf", "page": 12})
    chain = QAChain(_store_with_indexed_docs([only]))

    context = chain._build_context([only])

    assert "Page header context:" not in context


def test_missing_metadata_gets_no_header() -> None:
    """Docs without valid source/page metadata are left untouched."""
    bare = Document("No metadata chunk.", metadata={})
    chain = QAChain(_store_with_indexed_docs([bare]))

    context = chain._build_context([bare])

    assert "Page header context:" not in context


def test_header_excerpt_is_bounded() -> None:
    """The prepended header never exceeds _PAGE_HEADER_EXCERPT_CHARS."""
    big_header = "H" * 2000
    header_doc = Document(
        big_header, metadata={"source": "ar.pdf", "page": 5}
    )
    rows_doc = Document(
        "Data row.", metadata={"source": "ar.pdf", "page": 5}
    )
    chain = QAChain(_store_with_indexed_docs([header_doc, rows_doc]))

    context = chain._build_context([rows_doc])

    assert "H" * 601 not in context
    assert "H" * 600 in context


def test_pat_rows_chunk_sees_standalone_consolidated_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page-69 regression: the PAT figure chunk's prompt carries the
    Standalone/Consolidated scope header, and citations stay unchanged."""
    header_doc, rows_doc = _page69_docs()
    store = _store_with_indexed_docs([header_doc, rows_doc])
    monkeypatch.setattr(store, "search", lambda _q, k=4: [rows_doc])
    clients = _install_fake_groq(
        monkeypatch,
        lambda **_kwargs: _make_completion(_PAT_A),
    )

    result = QAChain(store).answer(_PAT_Q)

    user_msg = clients[0].completions.calls[0]["messages"][1]["content"]
    assert "Page header context:" in user_msg
    assert "Standalone Consolidated" in user_msg
    assert "Profit for the year" in user_msg
    # Citations still reference only the retrieved chunk's page.
    assert result["sources"][0]["page"] == 69
    assert result["sources"][0]["source"] == "ar.pdf"


def test_system_prompt_forbids_unguessed_scope_assignment() -> None:
    """The anti-guessing rule is present in the system prompt."""
    store = _store_with_indexed_docs([])
    chain = QAChain(store)
    docs = [Document("x", metadata={"source": "a.pdf", "page": 1})]
    messages = chain._build_messages("q?", chain._build_context(docs))
    system = messages[0]["content"]
    assert "do NOT assign a scope or period" in system
