"""
text_processor.py
-----------------
Splits a list of LangChain Documents into smaller, overlapping chunks
suitable for embedding and semantic retrieval.

Each chunk inherits the full metadata of its parent Document, so the
`source` filename and `page` number are preserved all the way through
to the final answer citations.
"""

import logging
from typing import Union

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE

logger = logging.getLogger(__name__)


def split_documents(documents: list[Document]) -> list[Document]:
    """
    Split a list of Documents into overlapping text chunks.

    Each incoming Document (typically one PDF page) is split into one or
    more smaller Documents using RecursiveCharacterTextSplitter. The
    `source` and `page` metadata fields from the parent are carried over
    to every child chunk unchanged.

    Parameters
    ----------
    documents : list[Document]
        Non-empty list of LangChain Documents, as returned by
        pdf_processor.extract_pdf_text(). Each Document must have
        `page_content` (str) and a `metadata` dict containing at least
        the keys "source" and "page".

    Returns
    -------
    list[Document]
        Flat list of chunk Documents. Empty or whitespace-only chunks
        produced by the splitter are discarded. Every returned Document
        carries the same metadata as its parent.

    Raises
    ------
    TypeError
        If `documents` is not a list, or if any element is not a
        LangChain Document instance.
    ValueError
        If `documents` is an empty list, or if no non-empty chunks
        are produced after splitting.
    """

    # ------------------------------------------------------------------
    # 1. Input type validation
    # ------------------------------------------------------------------
    if not isinstance(documents, list):
        raise TypeError(
            f"Expected a list of Documents, got {type(documents).__name__}."
        )

    for index, item in enumerate(documents):
        if not isinstance(item, Document):
            raise TypeError(
                f"Item at index {index} is not a LangChain Document "
                f"(got {type(item).__name__})."
            )

    # ------------------------------------------------------------------
    # 2. Empty list validation
    # ------------------------------------------------------------------
    if len(documents) == 0:
        raise ValueError(
            "No documents provided. The document list must contain at "
            "least one Document."
        )

    # ------------------------------------------------------------------
    # 3. Build the splitter
    # ------------------------------------------------------------------
    # Separators are tried from left to right. The splitter uses the
    # first one that produces chunks within CHUNK_SIZE characters.
    # Trying paragraph breaks first preserves the most semantic
    # coherence; falling back to individual characters guarantees
    # the size limit is never exceeded.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    # ------------------------------------------------------------------
    # 4. Split and filter
    # ------------------------------------------------------------------
    raw_chunks: list[Document] = splitter.split_documents(documents)

    # Discard chunks whose text is entirely whitespace. These can arise
    # from pages that contain only headers, footers, or separator lines.
    chunks: list[Document] = [
        chunk for chunk in raw_chunks if chunk.page_content.strip()
    ]

    # ------------------------------------------------------------------
    # 5. Post-split validation
    # ------------------------------------------------------------------
    if not chunks:
        raise ValueError(
            "Splitting produced no non-empty chunks. "
            "All document content may be whitespace or separator text."
        )

    logger.info(
        "Split %d document page(s) into %d chunk(s) "
        "(chunk_size=%d, chunk_overlap=%d).",
        len(documents),
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )

    return chunks
