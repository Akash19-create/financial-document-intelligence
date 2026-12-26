"""
embeddings.py
-------------
Converts text into dense vector embeddings using a local Sentence
Transformers model.

The model is loaded lazily on first use and reused across all calls.
No API key is required. The model files are downloaded from Hugging Face
on the first use and cached locally by the sentence-transformers library.

Public functions
----------------
embed_documents(texts)  ->  2D numpy array  (n_texts, embedding_dim)
embed_query(text)       ->  1D numpy array  (embedding_dim,)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from src.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
# _model is None until the first call to _get_model(). After that it holds
# the loaded SentenceTransformer instance for the lifetime of the process.
# This avoids reloading model weights on every embed_documents / embed_query
# call, which would be prohibitively slow.
_model: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    """
    Return the shared SentenceTransformer instance, loading it on first call.

    Raises
    ------
    RuntimeError
        If the model cannot be loaded (e.g. the name is invalid or model
        files cannot be downloaded / read from cache).
    """
    global _model

    if _model is None:
        logger.info("Loading embedding model '%s'.", EMBEDDING_MODEL)
        try:
            # Imported lazily so PyTorch is not loaded at module import time.
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{EMBEDDING_MODEL}'. "
                "Ensure the model name is correct and that the model files "
                "are downloadable or already cached locally. "
                f"Original error: {exc}"
            ) from exc
        logger.info("Embedding model '%s' loaded successfully.", EMBEDDING_MODEL)

        # Limit PyTorch CPU threads to reduce memory footprint on
        # memory-constrained hosts (e.g. Streamlit Community Cloud).
        try:
            import torch

            torch.set_num_threads(2)
        except Exception:
            logger.debug(
                "Could not configure torch thread count.", exc_info=True
            )

    return _model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_documents(texts: list[str]) -> np.ndarray:
    """
    Embed a list of text strings into a 2D array of dense vectors.

    Each string is encoded independently. The resulting vectors are
    L2-normalised, so cosine similarity is equivalent to dot product.

    Parameters
    ----------
    texts : list[str]
        Non-empty list of non-empty strings to embed. Typically these are
        the `page_content` values of the chunk Documents produced by
        text_processor.split_documents().

    Returns
    -------
    numpy.ndarray
        2D array of shape (len(texts), embedding_dim) and dtype float32.
        Row i corresponds to texts[i].

    Raises
    ------
    TypeError
        If `texts` is not a list, or if any element is not a string.
    ValueError
        If `texts` is empty, or if any element is an empty or
        whitespace-only string.
    RuntimeError
        If the embedding model fails to encode the texts.
    """
    # --- type checks --------------------------------------------------------
    if not isinstance(texts, list):
        raise TypeError(
            f"Expected a list of strings, got {type(texts).__name__}."
        )

    for index, item in enumerate(texts):
        if not isinstance(item, str):
            raise TypeError(
                f"Item at index {index} is not a string "
                f"(got {type(item).__name__})."
            )

    # --- value checks -------------------------------------------------------
    if len(texts) == 0:
        raise ValueError(
            "texts must contain at least one string."
        )

    for index, item in enumerate(texts):
        if not item.strip():
            raise ValueError(
                f"Item at index {index} is an empty or whitespace-only string. "
                "Every text must contain at least one non-whitespace character."
            )

    # --- encode -------------------------------------------------------------
    model = _get_model()

    logger.debug("Embedding %d text(s).", len(texts))
    try:
        vectors: np.ndarray = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=16,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to embed {len(texts)} text(s). "
            f"Original error: {exc}"
        ) from exc

    logger.debug(
        "embed_documents produced array of shape %s.", vectors.shape
    )
    return vectors


def embed_query(text: str) -> np.ndarray:
    """
    Embed a single query string into a 1D array of dense values.

    Uses the same model and normalisation as embed_documents, so the
    resulting vector is directly comparable to document embeddings via
    dot product or L2 distance.

    Parameters
    ----------
    text : str
        Non-empty string to embed. Typically the user's question.

    Returns
    -------
    numpy.ndarray
        1D array of shape (embedding_dim,) and dtype float32.

    Raises
    ------
    TypeError
        If `text` is not a string.
    ValueError
        If `text` is empty or whitespace-only.
    RuntimeError
        If the embedding model fails to encode the text.
    """
    # --- type check ---------------------------------------------------------
    if not isinstance(text, str):
        raise TypeError(
            f"Expected a string, got {type(text).__name__}."
        )

    # --- value check --------------------------------------------------------
    if not text.strip():
        raise ValueError(
            "text must contain at least one non-whitespace character."
        )

    # --- encode -------------------------------------------------------------
    model = _get_model()

    logger.debug("Embedding query text.")
    try:
        vector: np.ndarray = model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to embed query text. "
            f"Original error: {exc}"
        ) from exc

    logger.debug("embed_query produced array of shape %s.", vector.shape)
    return vector
