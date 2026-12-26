"""Unit tests for src.text_processor.split_documents()."""

import pytest
from langchain_core.documents import Document

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.text_processor import split_documents


def _longest_suffix_prefix_overlap(left: str, right: str) -> int:
    """Return length of the longest suffix of left that prefixes right."""
    max_len = min(len(left), len(right))
    for length in range(max_len, 0, -1):
        if left.endswith(right[:length]):
            return length
    return 0


def test_splits_long_document_within_chunk_size() -> None:
    long_text = " ".join(f"item{i:04d}" for i in range(300))
    assert len(long_text) > CHUNK_SIZE

    doc = Document(
        page_content=long_text,
        metadata={"source": "report.pdf", "page": 1},
    )

    chunks = split_documents([doc])

    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)


def test_respects_configured_chunk_overlap() -> None:
    long_text = " ".join(f"word{i:04d}" for i in range(300))
    doc = Document(
        page_content=long_text,
        metadata={"source": "report.pdf", "page": 2},
    )

    chunks = split_documents([doc])

    assert len(chunks) >= 2
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        overlap_len = _longest_suffix_prefix_overlap(
            prev_chunk.page_content, next_chunk.page_content
        )
        assert 0 < overlap_len <= CHUNK_OVERLAP


def test_preserves_metadata_across_all_chunks() -> None:
    doc_one = Document(
        page_content=" ".join(f"alpha{i:04d}" for i in range(250)),
        metadata={"source": "annual.pdf", "page": 4, "section": "Revenue"},
    )
    doc_two = Document(
        page_content="Short disclosure on page nine.",
        metadata={"source": "notes.pdf", "page": 9},
    )

    chunks = split_documents([doc_one, doc_two])

    alpha_chunks = [c for c in chunks if c.metadata["source"] == "annual.pdf"]
    notes_chunks = [c for c in chunks if c.metadata["source"] == "notes.pdf"]

    assert len(alpha_chunks) > 1
    assert all(
        chunk.metadata == {"source": "annual.pdf", "page": 4, "section": "Revenue"}
        for chunk in alpha_chunks
    )
    assert len(notes_chunks) == 1
    assert notes_chunks[0].metadata == {"source": "notes.pdf", "page": 9}


def test_short_document_stays_single_chunk() -> None:
    doc = Document(
        page_content="Concise balance sheet note.",
        metadata={"source": "brief.pdf", "page": 1},
    )

    chunks = split_documents([doc])

    assert len(chunks) == 1
    assert chunks[0].page_content == "Concise balance sheet note."
    assert chunks[0].metadata == {"source": "brief.pdf", "page": 1}


def test_discards_whitespace_only_chunks_and_keeps_valid_chunks() -> None:
    docs = [
        Document(page_content="   \n\n\t  ", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Meaningful text.", metadata={"source": "a.pdf", "page": 2}),
    ]

    chunks = split_documents(docs)

    assert len(chunks) == 1
    assert chunks[0].page_content == "Meaningful text."
    assert chunks[0].metadata == {"source": "a.pdf", "page": 2}


def test_empty_list_raises_value_error() -> None:
    with pytest.raises(ValueError, match="No documents provided"):
        split_documents([])


def test_whitespace_only_documents_raise_value_error() -> None:
    docs = [
        Document(page_content="   \n\t  ", metadata={"source": "empty.pdf", "page": 1}),
    ]

    with pytest.raises(ValueError, match="no non-empty chunks"):
        split_documents(docs)


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "plain string",
        123,
        {"source": "a.pdf"},
        Document(page_content="single doc", metadata={"source": "a.pdf", "page": 1}),
    ],
)
def test_non_list_input_raises_type_error(bad_input) -> None:
    with pytest.raises(TypeError, match="Expected a list of Documents"):
        split_documents(bad_input)


def test_non_document_element_raises_type_error() -> None:
    valid_doc = Document(page_content="Valid text.", metadata={"source": "a.pdf", "page": 1})

    with pytest.raises(TypeError, match="not a LangChain Document"):
        split_documents([valid_doc, "not a document"])
