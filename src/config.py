"""
config.py
---------
Central configuration for the Financial Document Intelligence System.

All settings are loaded from environment variables (via .env) or fall back
to safe defaults. No API keys or secrets are ever printed or exposed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
# This file lives at <project_root>/src/config.py.
# .parent gives us src/, .parent again gives us the project root.
# Using an absolute path here means every other module that imports this
# config will resolve directories correctly regardless of where the
# Python process was launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
# Looks for .env at the project root. If the file is absent or a variable
# is already set in the shell environment, dotenv leaves it unchanged.
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# API credentials
# ---------------------------------------------------------------------------
# Resolution order: environment variable / .env first, then Streamlit Cloud
# secrets (st.secrets) as a fallback for hosted deployments where no .env
# file exists. An empty string is returned if neither provides a key.
# Validation is left to the modules that actually make API calls.
def _read_groq_api_key() -> str:
    """
    Return the Groq API key from the environment, falling back to
    Streamlit secrets. Never logs or prints the key; any failure
    (including running outside a Streamlit runtime) yields "".
    """
    key = os.getenv("GROQ_API_KEY", "")
    if key:
        return key
    try:
        import streamlit as st

        return str(st.secrets.get("GROQ_API_KEY", ""))
    except Exception:
        return ""


GROQ_API_KEY: str = _read_groq_api_key()


# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
# The Groq model to use for question answering.
# Resolution order: environment variable / .env first, then Streamlit Cloud
# secrets (st.secrets) as a fallback for hosted deployments where no .env
# file exists. The built-in default is Groq's recommended replacement for
# the deprecated llama-3.3-70b-versatile model.
# Default: openai/gpt-oss-120b.
_DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def _read_groq_model() -> str:
    """
    Return the Groq model name from the environment, falling back to
    Streamlit secrets, then to _DEFAULT_GROQ_MODEL. Never logs or prints
    secrets; any failure yields the default model.
    """
    model = os.getenv("GROQ_MODEL", "")
    if model:
        return model
    try:
        import streamlit as st

        secret = str(st.secrets.get("GROQ_MODEL", ""))
        if secret:
            return secret
    except Exception:
        pass
    return _DEFAULT_GROQ_MODEL


GROQ_MODEL: str = _read_groq_model()

# The Sentence Transformers model used to convert text into vector embeddings.
# Runs locally — no API key or internet connection required after first download.
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------
# Maximum number of characters in each text chunk fed to the embedding model.
CHUNK_SIZE: int = 1000

# Number of characters that consecutive chunks share with each other.
# Overlap prevents a sentence that falls on a chunk boundary from losing context.
CHUNK_OVERLAP: int = 200

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
# Number of document chunks returned by the vector store for each question.
# A higher value gives the LLM more context but increases prompt length.
TOP_K: int = 4

# ---------------------------------------------------------------------------
# Hybrid retrieval
# ---------------------------------------------------------------------------
# When True, VectorStore.search(method="auto") fuses dense FAISS results
# with sparse BM25 results via Reciprocal Rank Fusion. Set to False to
# restore dense-only retrieval without code changes.
HYBRID_RETRIEVAL: bool = True

# Reciprocal Rank Fusion constant (standard value).
RRF_K: int = 60

# Number of candidates each retriever contributes to the fusion step.
# Kept larger than TOP_K so fusion has real candidates to reorder.
HYBRID_CANDIDATES: int = 20

# Maximum chunks admitted per (source, page) pair during fusion.
# Set to 0 to disable per-page diversification entirely.
MAX_CHUNKS_PER_PAGE: int = 2

# Okapi BM25 parameters.
BM25_K1: float = 1.5
BM25_B: float = 0.75

# When True, common English/question words are removed from the QUERY-side
# BM25 token list only (document indexing is unaffected).
BM25_STOPWORD_FILTER: bool = True

# When True, candidates that explicitly define a queried acronym
# (e.g. "Business Responsibility and Sustainability Report (BRSR)")
# receive a bounded additive boost as a third RRF signal.
ACRONYM_DEFINITION_BOOST: bool = True

# When True, each document's BM25 profile additionally includes the
# tokens of its IMMEDIATE neighbours that share the same (source, page)
# — derived state only, rebuilt with the BM25 index, never persisted.
BM25_CONTEXTUAL_TOKENS: bool = True

# When True, immediate same-(source, page) neighbours of the top fused
# candidates that are already inside the dense/sparse candidate pool
# receive a bounded additive RRF boost (table header/row reunification).
PAGE_CONTEXT_PROMOTION: bool = True

# How many top fused candidates contribute same-page neighbours to the
# promotion signal. Only pool members are ever promoted.
PAGE_CONTEXT_TOP_M: int = 10

# When True, spaced thousands-grouped numbers such as "48 , 057" are
# canonicalised to "48057". Ambiguous or malformed groupings are still
# preserved verbatim and adjacent independent numbers never merge.
SPACED_NUMBER_NORM: bool = True

# When True, well-known financial acronyms in the QUERY are expanded with
# their literal terms (e.g. PAT -> profit, after, tax) because reports
# typically spell the concept out rather than printing the abbreviation.
# The original acronym token is always preserved. Query-side only —
# document tokenisation and BM25 document profiles are unaffected.
QUERY_ACRONYM_EXPANSIONS: bool = True

# When True, two-digit financial-year shorthand in the QUERY is expanded to
# the canonical four-digit form before tokenisation (e.g. FY24-25 becomes
# FY2024-25, which the period patterns then resolve to the shared
# "fy2024-2025"/"2024-2025" tokens used by the indexed documents).
# Query-side only — document tokenisation and BM25 profiles are unaffected.
FY_SHORTHAND_EXPANSION: bool = True

# When True, source citations whose chunks share no meaningful evidence
# terms with the question and answer are omitted from the sources list.
# Citations with at least weak textual overlap are always retained, and
# one citation per (source, page) is preserved either way.
PRUNE_UNMATCHED_CITATIONS: bool = True

# Minimum weighted evidence score for a citation to count as "meaningful"
# when stronger evidence exists elsewhere. Citations scoring below this
# are pruned only if at least one citation reaches the threshold, so
# qualitative questions with no figure-bearing chunks keep their citations.
MIN_CITATION_EVIDENCE_SCORE: int = 3

# ---------------------------------------------------------------------------
# Storage paths
# ---------------------------------------------------------------------------
# Where uploaded PDF files are saved on disk.
# Directory creation is handled by the modules that use these paths.
UPLOAD_DIR: Path = PROJECT_ROOT / "data" / "uploads"

# Where the FAISS vector index and its companion metadata file are stored.
VECTOR_STORE_DIR: Path = PROJECT_ROOT / "data" / "vector_store"
