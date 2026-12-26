"""
vector_store.py
---------------
Stores document embeddings in a FAISS index and retrieves relevant
documents using vector similarity search.

Documents and their SHA-256 file hashes are persisted alongside
the FAISS index so that citations and duplicate detection survive
application restarts.

Persistence safety
------------------
Every save writes three files atomically:

  index.faiss      — the binary FAISS index
  metadata.pkl     — documents, hashes, and store metadata
  manifest.json    — generation counter + SHA-256 digests of the two
                     data files above

The manifest is always written last.  On load, the two data-file digests
are recomputed and compared against the manifest.  If either digest does
not match, the load is rejected — preventing the store from silently
combining index and metadata files that were written in different saves
(e.g. after a crash between the two os.replace calls).

A monotonically increasing `generation` integer in the manifest gives
each complete save a unique identity, making it easy to detect partial
or mismatched states even when file timestamps are unreliable.
"""

import hashlib
import json
import logging
import math
import os
import pickle
import re
import tempfile
import threading
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document

from src.config import (
    ACRONYM_DEFINITION_BOOST,
    BM25_B,
    BM25_CONTEXTUAL_TOKENS,
    BM25_K1,
    BM25_STOPWORD_FILTER,
    FY_SHORTHAND_EXPANSION,
    HYBRID_CANDIDATES,
    HYBRID_RETRIEVAL,
    MAX_CHUNKS_PER_PAGE,
    PAGE_CONTEXT_PROMOTION,
    PAGE_CONTEXT_TOP_M,
    QUERY_ACRONYM_EXPANSIONS,
    RRF_K,
    SPACED_NUMBER_NORM,
    TOP_K,
    VECTOR_STORE_DIR,
)
from src.embeddings import embed_documents, embed_query

logger = logging.getLogger(__name__)

INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.pkl"
MANIFEST_PATH = VECTOR_STORE_DIR / "manifest.json"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sha256_of_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file's contents."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_manifest(path: Path) -> dict:
    """
    Read and minimally validate the manifest file.

    Returns the parsed dict on success.  Raises RuntimeError on any
    problem so the caller can surface a consistent message.
    """
    try:
        with path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read manifest file '{path}': {exc}"
        ) from exc

    if not isinstance(manifest, dict):
        raise RuntimeError("manifest.json has an unexpected format (not a dict).")

    for key in ("generation", "index_sha256", "metadata_sha256"):
        if key not in manifest:
            raise RuntimeError(
                f"manifest.json is missing required key '{key}'."
            )

    generation = manifest["generation"]
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise RuntimeError(
            "manifest.json 'generation' must be a positive integer."
        )
    for key in ("index_sha256", "metadata_sha256"):
        value = manifest[key]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise RuntimeError(
                f"manifest.json '{key}' is not a valid lowercase SHA-256 digest."
            )

    return manifest


def _validate_document(doc: Document, index: int) -> None:
    """
    Raise ValueError if *doc* is missing any required field.

    Checks:
      - page_content is a non-empty string.
      - metadata is a dict with a non-empty string 'source'.
      - metadata['page'] is a positive integer.
    """
    if not isinstance(doc.page_content, str) or not doc.page_content.strip():
        raise ValueError(
            f"Document at index {index} has empty or whitespace-only page_content."
        )

    if not isinstance(doc.metadata, dict):
        raise ValueError(
            f"Document at index {index} has a non-dict metadata field."
        )

    source = doc.metadata.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(
            f"Document at index {index} has a missing or empty metadata 'source'."
        )

    page = doc.metadata.get("page")
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise ValueError(
            f"Document at index {index} has an invalid metadata 'page' value "
            f"(got {page!r}). Expected a positive integer."
        )


# ---------------------------------------------------------------------------
# Sparse (BM25) retrieval helpers
# ---------------------------------------------------------------------------
#
# The tokenizer is shared by the BM25 index builder and query side so that
# financial formatting normalises symmetrically: "₹1,075", "₹ 1,075" and
# "1075" all produce the token "1075". All numeric canonicalisation goes
# through decimal.Decimal — never float — so no numeric meaning is ever
# changed; only formatting (grouping separators, currency symbols, signs,
# percent marks) is removed.

# Financial-year / period patterns. These are matched and masked BEFORE the
# generic number pass so that "FY2024-25", "FY 2024-25", "FY 2024–25",
# "fy2024/25" and "2024-25" all resolve to shared canonical tokens.
_PERIOD_RES = (
    (
        re.compile(r"(?i)\bfy\s*[-–/]?\s*(\d{4})\s*[-–/]\s*(\d{2,4})"),
        "fy_range",
    ),
    (
        re.compile(r"(?i)\bfy\s*[-–/]?\s*(\d{4})(?!\s*[-–/]\s*\d)"),
        "fy_year",
    ),
    (
        re.compile(r"(?<![\d/-])((?:19|20)\d{2})\s*[-–/]\s*(\d{2,4})(?![\d/-])"),
        "year_range",
    ),
)

# Numeric literal: optional parenthesised negative, optional currency symbol,
# optional sign, a digit body containing only digits and ,.'’ separators,
# optional percent mark. Whitespace is never part of the body, so two
# adjacent numbers can never be merged into one token.
_NUM_RE = re.compile(
    r"(?=[(\[₹$€£\-+−\d])"
    r"(?P<neg>\(\s*)?(?P<cur>[₹$€£])?\s*(?P<sign>[-+−])?"
    r"(?P<body>\d(?:[\d,.'’]*\d)?)"
    r"(?P<pct>\s*%)?\s*(?P<negclose>\))?",
    re.IGNORECASE,
)

# Spaced thousands-grouped literal: same envelope as _NUM_RE but the digit
# body allows whitespace around ,.'’ separators, e.g. "48 , 057" or
# "12 , 34 , 567" produced by letter-spaced PDF extraction. The trailing
# and leading guards prevent partial matches inside longer digit runs or
# malformed decimals such as "3.14.15".
_SPACED_NUM_RE = re.compile(
    r"(?<![\d.,])"
    r"(?=[(\[₹$€£\-+−\d])"
    r"(?P<neg>\(\s*)?(?P<cur>[₹$€£])?\s*(?P<sign>[-+−])?"
    r"(?P<body>\d{1,3}(?:[   ]*[,.'’][   ]*\d{1,3})+)"
    r"(?P<pct>\s*%)?\s*(?P<negclose>\))?"
    r"(?![\d.,])",
    re.IGNORECASE,
)

_SPACES_RE = re.compile(r"[   ]+")

# Plain alphanumeric word tokens (the text remaining after numbers and
# protected period spans have been masked out).
_WORD_RE = re.compile(r"[a-z0-9]+")

# Very short alphabetic fragments produced by letter-spaced headers such as
# "Y ear en d ed" — consecutive runs are additionally emitted joined.
_SHORT_ALPHA_RE = re.compile(r"^[a-z]{1,3}$")


def _canonical_year_range(first: str, second: str) -> str:
    """Normalise a year range to a 4-digit end year ('2024-25' -> '2024-2025')."""
    second = second.strip()
    if len(second) == 2:
        second = "20" + second
    return f"{first}-{second}"


def _period_tokens(kind: str, match: "re.Match") -> list[str]:
    """Emit canonical tokens for a protected financial-period match."""
    if kind == "fy_range":
        span = _canonical_year_range(match.group(1), match.group(2))
        return [f"fy{span}", span]
    if kind == "fy_year":
        year = match.group(1)
        return [f"fy{year}", year]
    return [_canonical_year_range(match.group(1), match.group(2))]


def _canonical_number(body: str) -> "str | None":
    """
    Canonicalise a numeric literal via Decimal, or return None when the
    grouping pattern is ambiguous (the caller then preserves the raw text).

    Separators (, ' ’) are honoured only for unambiguous grouping: the last
    group must have exactly 3 digits and every earlier group 1-3 digits.
    """
    s = body.strip()
    if not s or s.count(".") > 1:
        return None
    int_part, _, frac = s.partition(".")
    if frac and not frac.isdigit():
        return None
    if re.search(r"[,'’]", int_part):
        groups = re.split(r"[,'’]", int_part)
        if (
            len(groups) < 2
            or not all(g.isdigit() for g in groups)
            or not 1 <= len(groups[0]) <= 3
            or any(not 1 <= len(g) <= 3 for g in groups[1:-1])
            or len(groups[-1]) != 3
        ):
            return None
        digits = "".join(groups)
    else:
        if not int_part.isdigit():
            return None
        digits = int_part
    if not digits:
        return None
    try:
        value = Decimal(f"{digits}.{frac}" if frac else digits)
    except InvalidOperation:
        return None
    if value == 0:
        return "0"
    # format(..., "f") avoids scientific notation such as 1E+3.
    return format(value.normalize(), "f")


def _signed_number_tokens(match: "re.Match", canonical: str) -> list[str]:
    """Emit canonical token(s) for a validated numeric literal match."""
    negative = (
        bool(match.group("neg")) and bool(match.group("negclose"))
    ) or match.group("sign") in ("-", "−")
    tokens = []
    if negative and canonical != "0":
        tokens.append(f"-{canonical}")
    tokens.append(canonical)
    if match.group("pct"):
        tokens.append("percent")
    return tokens


def _number_tokens(match: "re.Match") -> list[str]:
    """Emit canonical token(s) for a numeric literal match."""
    body = match.group("body")
    canonical = _canonical_number(body)
    if canonical is None:
        # Ambiguous or malformed grouping: preserve the original text so we
        # never merge values that may be different (e.g. "1,5" stays "1,5").
        return [body]
    return _signed_number_tokens(match, canonical)


def _spaced_number_tokens(match: "re.Match") -> "list[str] | None":
    """
    Canonicalise a spaced-grouped numeric literal ("48 , 057").

    Returns None when the despaced grouping is ambiguous — the caller then
    leaves the text untouched so ordinary tokenisation preserves the
    individual numbers exactly as before.
    """
    despaced = _SPACES_RE.sub("", match.group("body"))
    canonical = _canonical_number(despaced)
    if canonical is None:
        return None
    return _signed_number_tokens(match, canonical)


def _squash_short_alpha_runs(tokens: list[str]) -> list[str]:
    """
    For runs of short (<=3 char) alphabetic fragments — typical of
    letter-spaced table headers — additionally emit the joined form so that
    "Y ear en d ed" also produces "yearended". Additive only: the
    individual fragments are always kept.
    """
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if _SHORT_ALPHA_RE.match(tokens[i]):
            j = i
            while j < n and _SHORT_ALPHA_RE.match(tokens[j]):
                j += 1
            run = tokens[i:j]
            out.extend(run)
            for a in range(0, len(run), 5):
                chunk = run[a : a + 5]
                if len(chunk) >= 2:
                    out.append("".join(chunk))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return out


def _bm25_tokens(text: str) -> list[str]:
    """
    Tokenise text for BM25 using the financial-aware normalisation above.

    Protected period spans are masked first, then numeric literals, then
    plain word tokens; positions are preserved so results stay deterministic.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    text = unicodedata.normalize("NFKC", text).lower()
    chars = list(text)
    events: list[tuple[int, list[str]]] = []

    period_hits = []
    for pattern, kind in _PERIOD_RES:
        for m in pattern.finditer(text):
            period_hits.append((m.start(), m.end(), kind, m))
    period_hits.sort(key=lambda hit: hit[0])
    occupied_until = -1
    for start, end, kind, m in period_hits:
        if start < occupied_until:
            continue
        occupied_until = end
        events.append((start, _period_tokens(kind, m)))
        for i in range(start, end):
            chars[i] = " "

    masked = "".join(chars)
    if SPACED_NUMBER_NORM:
        for m in _SPACED_NUM_RE.finditer(masked):
            spaced_tokens = _spaced_number_tokens(m)
            if spaced_tokens is None:
                # Ambiguous grouping — leave the text for the normal
                # number pass so individual numbers are preserved.
                continue
            events.append((m.start(), spaced_tokens))
            for i in range(m.start(), m.end()):
                chars[i] = " "

    masked = "".join(chars)
    for m in _NUM_RE.finditer(masked):
        events.append((m.start(), _number_tokens(m)))
        for i in range(m.start(), m.end()):
            chars[i] = " "

    masked = "".join(chars)
    for m in _WORD_RE.finditer(masked):
        events.append((m.start(), [m.group(0)]))

    events.sort(key=lambda event: event[0])
    tokens = [token for _, token_list in events for token in token_list]
    return _squash_short_alpha_runs(tokens)


# Common English function words and question phrasing. Removed from the
# QUERY-side BM25 token list only — document indexing is untouched, so
# document frequencies and the derived BM25 index are unaffected.
_BM25_STOPWORDS = frozenset({
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "may", "me", "might", "must", "my", "no", "not", "of", "on", "or",
    "our", "per", "shall", "should", "so", "stand", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "under", "up", "upon", "vs", "was", "we",
    "were", "what", "when", "where", "which", "who", "whom", "whose",
    "why", "will", "with", "would", "you", "your", "uploaded",
})


# Well-known financial acronyms expanded on the QUERY side only. Reports
# routinely spell these concepts out ("Profit for the year", "earnings
# per share") rather than printing the abbreviation, so the literal
# acronym token alone has weak document-side evidence. Matching is
# whole-token and case-insensitive (tokens are already lowercased), so
# words merely containing the acronym ("patent", "patron") never expand.
# Deliberately minimal — extend only with mappings verified against the
# corpus, never speculatively.
_QUERY_ACRONYM_EXPANSIONS = {
    "pat": ("profit", "after", "tax"),
}

# Two-digit financial-year shorthand such as "FY24-25", "FY 24–25" or
# "FY23/24". The period patterns only canonicalise four-digit start years,
# so shorthand would otherwise degrade into noise tokens ("fy", "24",
# "-25"). Rewriting to the four-digit form lets the existing fy_range
# pattern emit the same "fy2024-2025"/"2024-2025" tokens the indexed
# documents carry. The (?!\d) guard keeps already-normalised four-digit
# years ("FY2024-25") and longer digit runs untouched.
_FY_SHORTHAND_RE = re.compile(
    r"(?i)\bfy\s*(\d{2})\s*[-–/]\s*(\d{2})(?!\d)"
)


def _expand_fy_shorthand(text: str) -> str:
    """Rewrite two-digit FY ranges to four-digit form (query-side only)."""
    return _FY_SHORTHAND_RE.sub(
        lambda m: f"FY20{m.group(1)}-20{m.group(2)}", text
    )


def _bm25_query_tokens(text: str) -> list[str]:
    """
    Tokenise a query for BM25 with common stopwords removed and known
    financial acronyms expanded with their literal terms.

    If stopword filtering would leave nothing, the unfiltered token list
    is used so a stopword-only query degrades to the previous behaviour
    rather than to an empty sparse ranking. Expansion tokens are appended
    once each, deterministically, after the original tokens.
    """
    if FY_SHORTHAND_EXPANSION and isinstance(text, str):
        text = _expand_fy_shorthand(text)
    tokens = _bm25_tokens(text)
    filtered = [t for t in tokens if t not in _BM25_STOPWORDS]
    base = filtered or tokens
    if not QUERY_ACRONYM_EXPANSIONS:
        return base
    expanded = list(base)
    for token in base:
        for extra in _QUERY_ACRONYM_EXPANSIONS.get(token, ()):
            if extra not in expanded:
                expanded.append(extra)
    return expanded


# Ordinary domain words that must never be treated as acronym candidates,
# even inside an explicit acronym-definition question.
_DEFINITION_COMMON_TOKENS = frozenset({
    "abbreviation", "acronym", "amount", "annual", "asset", "assets",
    "board", "business", "called", "capital", "cash", "company",
    "consolidated", "cost", "customer", "debt", "definition", "director",
    "earnings", "employee", "equity", "expense", "expenses", "figure",
    "financial", "form", "full", "group", "income", "interest", "known",
    "liabilities", "liability", "long", "margin", "mean", "meaning",
    "means", "name", "net", "number", "period", "price", "profit",
    "purchase", "ratio", "report", "reporting", "reserve", "revenue",
    "sale", "sales", "section", "share", "short", "standalone", "tax",
    "term", "total", "value", "versus", "vs", "year",
})

# Phrasing that marks a question as asking for a definition/expansion.
_DEFINITION_INTENT_RE = re.compile(
    r"(?i)\b(?:stand(?:s|ing)?\s+for|full\s+form|short\s+form|"
    r"long\s+form|abbreviations?|acronyms?|initialisms?|"
    r"meaning\s+of|expands?|expansion)\b"
)

# Raw (case-preserving) word tokens used for acronym-candidate detection.
_QUERY_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9&]{1,9}")

# Compiled "(BRSR)" / "BRSR (" patterns, cached per acronym.
_ACRONYM_DEF_PATTERNS: dict = {}


def _definition_query_acronyms(query: str) -> list[str]:
    """
    Return likely acronym candidates from an acronym-definition question.

    Two gates keep ordinary words out:

    1. Intent gate — the query must contain definition phrasing such as
       "stand for", "full form", "abbreviation", or "meaning of".
    2. Token gate — the token must not be a stopword or common domain
       word, and must either appear in ALL-CAPS in the raw query or be
       short (<=8 chars) like a typical acronym.

    Returns uppercase acronym forms (e.g. "BRSR") so that "brsr" and
    "BRSR" queries both match the same document-side pattern. Explicit
    (all-caps) candidates are returned before implicit ones; at most
    three are kept to bound stacked boosts.
    """
    if not isinstance(query, str) or not _DEFINITION_INTENT_RE.search(query):
        return []
    explicit: list[str] = []
    implicit: list[str] = []
    for m in _QUERY_WORD_RE.finditer(query):
        tok = m.group(0)
        lower = tok.lower()
        if (
            lower in _BM25_STOPWORDS
            or lower in _DEFINITION_COMMON_TOKENS
            or sum(c.isalpha() for c in tok) < 2
        ):
            continue
        upper = tok.upper()
        if upper not in explicit and upper not in implicit:
            if tok == upper:
                explicit.append(upper)
            elif len(tok) <= 8:
                implicit.append(upper)
    return (explicit + implicit)[:3]


def _defines_acronym(text: str, acronym: str) -> bool:
    """
    Return True when *text* defines *acronym* — i.e. the UPPERCASE form
    appears parenthesised "(BRSR)" or introduces a parenthesised expansion
    "BRSR (". The match is case-sensitive on the document side, so
    lowercase prose mentions never qualify.
    """
    pattern = _ACRONYM_DEF_PATTERNS.get(acronym)
    if pattern is None:
        pattern = re.compile(
            r"\(\s*" + re.escape(acronym) + r"\s*\)"
            r"|" + re.escape(acronym) + r"\s*\("
        )
        _ACRONYM_DEF_PATTERNS[acronym] = pattern
    return pattern.search(text) is not None


def _acronym_definition_rank(
    acronyms: list[str],
    dense_indices: list[int],
    sparse_results: list[tuple[int, float]],
    documents: list,
) -> list[int]:
    """
    Return the subset of fused candidates that explicitly define one of
    *acronyms*, ordered by each document's best rank across the dense and
    sparse lists (document index breaks ties). Deterministic and bounded:
    only candidates already retrieved are scanned.
    """
    if not acronyms:
        return []
    candidate_set = set(dense_indices)
    candidate_set.update(i for i, _ in sparse_results)
    definers = []
    for idx in candidate_set:
        if not (0 <= idx < len(documents)):
            continue
        text = documents[idx].page_content
        if any(_defines_acronym(text, a) for a in acronyms):
            definers.append(idx)

    def _key(idx: int):
        ranks = [r for r, i in enumerate(dense_indices, 1) if i == idx]
        ranks += [r for r, (i, _) in enumerate(sparse_results, 1) if i == idx]
        return (min(ranks) if ranks else 10**9, idx)

    definers.sort(key=_key)
    return definers


def _page_key(document) -> tuple:
    """(source, page) identity used for same-page neighbour checks."""
    metadata = document.metadata
    meta = metadata if isinstance(metadata, dict) else {}
    return (meta.get("source"), meta.get("page"))


def _contextual_token_lists(documents: list) -> list[list[str]]:
    """
    Return per-document BM25 token lists enriched with the tokens of each
    document's IMMEDIATE neighbours that share the same (source, page).

    Long tables are split across consecutive chunks, which can orphan data
    rows from their column headers. Including the adjacent same-page
    chunks' tokens lets a row chunk match header terms (e.g. "Standalone",
    "Consolidated", "FY 2024-25") without ever mixing content across pages
    or source documents. Index-adjacency is required, so non-consecutive
    same-page chunks do not enrich each other.
    """
    base = [_bm25_tokens(doc.page_content) for doc in documents]
    keys = [_page_key(doc) for doc in documents]
    enriched: list[list[str]] = []
    for i, tokens in enumerate(base):
        merged = list(tokens)
        for j in (i - 1, i + 1):
            if 0 <= j < len(documents) and keys[j] == keys[i]:
                merged.extend(base[j])
        enriched.append(merged)
    return enriched


class _BM25Index:
    """
    In-memory Okapi BM25 index derived from the store's documents.

    This is derived state only — it is rebuilt lazily whenever the
    underlying document list changes and is never persisted, so the FAISS
    persistence format is completely unaffected.
    """

    __slots__ = ("doc_freqs", "doc_lengths", "df", "doc_count", "avgdl", "k1", "b")

    def __init__(self, documents: list, k1: float, b: float) -> None:
        self.doc_freqs: list[Counter] = []
        self.doc_lengths: list[int] = []
        self.df: Counter = Counter()
        self.k1 = k1
        self.b = b
        if BM25_CONTEXTUAL_TOKENS:
            token_lists = _contextual_token_lists(documents)
        else:
            token_lists = [
                _bm25_tokens(doc.page_content) for doc in documents
            ]
        for tokens in token_lists:
            freqs = Counter(tokens)
            self.doc_freqs.append(freqs)
            self.doc_lengths.append(len(tokens))
            for token in freqs:
                self.df[token] += 1
        self.doc_count = len(documents)
        self.avgdl = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )

    def search(
        self, query_tokens: list[str], top_n: int
    ) -> list[tuple[int, float]]:
        """
        Return up to *top_n* ``(document_index, score)`` pairs ordered by
        descending score with document index as the deterministic tie-break.
        Documents sharing no query term are excluded.
        """
        if self.doc_count == 0 or not query_tokens or top_n <= 0:
            return []
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        scores: dict[int, float] = {}
        for token in dict.fromkeys(query_tokens):
            df = self.df.get(token, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
            for i, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(token, 0)
                if tf == 0:
                    continue
                length_norm = self.k1 * (
                    1.0 - self.b + self.b * self.doc_lengths[i] / avgdl
                )
                scores[i] = scores.get(i, 0.0) + idf * (
                    tf * (self.k1 + 1.0)
                ) / (tf + length_norm)
        ranked = sorted(
            ((i, s) for i, s in scores.items() if s > 0),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_n]


def _rrf_scores(
    dense_indices: list[int],
    sparse_results: list[tuple[int, float]],
    extra_ranked: list[int] | None = None,
) -> dict[int, float]:
    """
    Accumulate RRF scores: ``1 / (RRF_K + rank)`` per ranked list.
    ``extra_ranked`` is an optional additive list — it can lift a
    document but never demote one.
    """
    scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_indices, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    for rank, (idx, _score) in enumerate(sparse_results, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    if extra_ranked:
        for rank, idx in enumerate(extra_ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    return scores


def _fused_index_order(scores: dict[int, float]) -> list[int]:
    """Fused ranking order: descending score, ascending index on ties."""
    return sorted(scores, key=lambda i: (-scores[i], i))


def _page_context_rank(
    fused_order: list[int],
    documents: list,
    top_m: int,
) -> list[int]:
    """
    Return same-(source, page) neighbours of the top *top_m* fused
    candidates that are themselves inside the fused candidate pool.

    Long tables are split across consecutive chunks; a high-ranking chunk
    is evidence that its immediate same-page neighbours may carry the
    complementary rows or headers. Only pool members (documents already
    scored by dense or sparse retrieval) are ever promoted, ordered by
    their fused position — deterministic and bounded.
    """
    if top_m <= 0 or not fused_order:
        return []
    in_pool = set(fused_order)
    position = {idx: rank for rank, idx in enumerate(fused_order)}
    promoted: set[int] = set()
    for idx in fused_order[:top_m]:
        if not (0 <= idx < len(documents)):
            continue
        key = _page_key(documents[idx])
        for j in (idx - 1, idx + 1):
            if (
                0 <= j < len(documents)
                and j in in_pool
                and j not in promoted
                and _page_key(documents[j]) == key
            ):
                promoted.add(j)
    return sorted(promoted, key=lambda i: (position[i], i))


def _fuse_rankings(
    dense_indices: list[int],
    sparse_results: list[tuple[int, float]],
    documents: list,
    k: int,
    extra_ranked: list[int] | None = None,
) -> list[int]:
    """
    Fuse dense and sparse rankings with Reciprocal Rank Fusion.

    ``score(doc) = sum over lists of 1 / (RRF_K + rank)``. Ties resolve to
    the lower document index for determinism. ``extra_ranked`` is an
    optional third ranking contributing the same bounded, additive RRF
    weight — it can lift a document but never demote one. A soft
    per-(source, page) cap diversifies results, but a second fill pass
    guarantees the cap can never hide relevant chunks when they are
    needed to reach *k*.
    """
    ordered = _fused_index_order(
        _rrf_scores(dense_indices, sparse_results, extra_ranked)
    )

    cap = (
        MAX_CHUNKS_PER_PAGE
        if isinstance(MAX_CHUNKS_PER_PAGE, int)
        and not isinstance(MAX_CHUNKS_PER_PAGE, bool)
        and MAX_CHUNKS_PER_PAGE > 0
        else 0
    )
    final: list[int] = []
    added: set[int] = set()
    page_counts: dict[tuple, int] = {}

    # Pass 1: admit chunks while respecting the per-page cap.
    for idx in ordered:
        if len(final) >= k:
            break
        if not (0 <= idx < len(documents)):
            continue
        if cap:
            metadata = documents[idx].metadata
            meta = metadata if isinstance(metadata, dict) else {}
            key = (meta.get("source"), meta.get("page"))
            if page_counts.get(key, 0) >= cap:
                continue
            page_counts[key] = page_counts.get(key, 0) + 1
        final.append(idx)
        added.add(idx)

    # Pass 2 (fill-back): if the cap left slots unfilled, admit the best
    # remaining chunks regardless of the cap so distinct tables on one
    # page are never hidden when they are needed.
    if len(final) < k:
        for idx in ordered:
            if len(final) >= k:
                break
            if idx in added or not (0 <= idx < len(documents)):
                continue
            final.append(idx)
            added.add(idx)

    return final


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------

class VectorStore:
    """Manage document embeddings and their associated metadata."""

    def __init__(self):
        self._lock = threading.RLock()
        self.index = None
        self.documents: list[Document] = []
        self.document_hashes: list[str] = []
        self.file_hashes: set[str] = set()
        # Lazily-built BM25 index; cleared on every state commit so it can
        # never serve stale document references after a mutation.
        self._bm25_cache = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_existing_consistency(self) -> None:
        """Raise RuntimeError if in-memory index and metadata counts disagree."""
        index_count = 0 if self.index is None else self.index.ntotal
        doc_count = len(self.documents)
        hash_count = len(self.document_hashes)

        if index_count != doc_count:
            raise RuntimeError(
                f"Index and document counts do not match "
                f"(index.ntotal={index_count}, documents={doc_count}, "
                f"document_hashes={hash_count})."
            )

        if hash_count != doc_count:
            raise RuntimeError(
                f"Document hash count does not match document count "
                f"(index.ntotal={index_count}, documents={doc_count}, "
                f"document_hashes={hash_count})."
            )

    def _commit_state(
        self,
        index,
        documents: list[Document],
        document_hashes: list[str],
        file_hashes: set[str],
    ) -> None:
        """Replace all core store attributes with rollback on interruption."""
        # Every mutation path (add/remove/load) funnels through here, so
        # dropping the derived BM25 cache guarantees it is always rebuilt
        # from the current document list — stale references cannot survive.
        self._bm25_cache = None
        previous_index = self.index
        previous_documents = self.documents
        previous_document_hashes = self.document_hashes
        previous_file_hashes = self.file_hashes
        try:
            self.index = index
            self.documents = documents
            self.document_hashes = document_hashes
            self.file_hashes = file_hashes
        except BaseException:
            self.index = previous_index
            self.documents = previous_documents
            self.document_hashes = previous_document_hashes
            self.file_hashes = previous_file_hashes
            raise

    @staticmethod
    def _validate_hash(file_hash: str) -> None:
        """Validate a SHA-256 hexadecimal digest."""
        if not isinstance(file_hash, str):
            raise TypeError("file_hash must be a string.")

        if not re.fullmatch(r"[0-9a-fA-F]{64}", file_hash):
            raise ValueError(
                "file_hash must contain exactly 64 hexadecimal characters."
            )

    def _next_generation(self) -> int:
        """
        Return the next generation number to use when saving.

        Reads the current manifest if one exists and increments its
        generation counter.  Returns 1 when no manifest is present yet.

        Raises
        ------
        RuntimeError
            If a manifest file exists but cannot be read or parsed.
            A corrupt manifest must be resolved explicitly rather than
            silently overwritten, because it may indicate a wider
            storage problem.
        """
        if MANIFEST_PATH.exists():
            try:
                manifest = _read_manifest(MANIFEST_PATH)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Cannot determine the next save generation because the "
                    f"existing manifest is unreadable: {exc} "
                    "Delete all store files and re-index your documents."
                ) from exc
            return manifest["generation"] + 1
        return 1

    # ------------------------------------------------------------------
    # add_documents
    # ------------------------------------------------------------------

    def add_documents(
        self,
        documents: list[Document],
        file_hash: str,
    ) -> None:
        """Embed and add documents, preventing duplicate PDF files."""
        with self._lock:
            if not isinstance(documents, list):
                raise TypeError("documents must be a list.")

            if not documents:
                raise ValueError("Cannot add an empty document list.")

            for i, doc in enumerate(documents):
                if not isinstance(doc, Document):
                    raise TypeError(
                        f"Item at index {i} is not a LangChain Document."
                    )
                # Validate page_content, metadata["source"], and metadata["page"]
                # before touching the index.  _validate_document() raises
                # ValueError with a precise message for any failing field.
                _validate_document(doc, i)

            self._validate_hash(file_hash)
            file_hash = file_hash.lower()

            # Fail fast if existing in-memory state is already inconsistent.
            self._check_existing_consistency()

            if file_hash in self.file_hashes:
                raise ValueError("This PDF has already been added to the vector store.")

            # --- all validation passed; generate embeddings ---------------
            vectors = np.asarray(
                embed_documents([doc.page_content for doc in documents]),
                dtype=np.float32,
            )

            if vectors.ndim != 2 or vectors.shape[0] != len(documents):
                raise ValueError("Embedding output has an invalid shape.")

            if not np.isfinite(vectors).all():
                raise ValueError("Embedding output contains invalid numeric values.")

            dimension = vectors.shape[1]
            if dimension == 0:
                raise ValueError("Embedding vectors have zero dimensions.")

            if self.index is not None and self.index.d != dimension:
                raise ValueError(
                    "Embedding dimension does not match the existing FAISS index."
                )

            # --- build updated index and metadata in local variables so
            #     existing instance attributes are untouched until validation
            #     passes ----------------------------------------------------
            if self.index is None:
                staging_index = faiss.IndexFlatL2(dimension)
            else:
                # faiss.clone_index produces a deep copy; self.index is unaffected.
                staging_index = faiss.clone_index(self.index)

            if not staging_index.is_trained:
                raise RuntimeError("FAISS index is not trained.")

            expected_total = staging_index.ntotal + len(documents)
            staging_index.add(vectors)

            if staging_index.ntotal != expected_total:
                raise RuntimeError(
                    f"FAISS add produced an unexpected vector count "
                    f"(expected {expected_total}, got {staging_index.ntotal})."
                )

            new_documents = self.documents + documents
            new_document_hashes = self.document_hashes + [file_hash] * len(documents)
            new_file_hashes = self.file_hashes | {file_hash}

            if (
                staging_index.ntotal != len(new_documents)
                or len(new_document_hashes) != len(new_documents)
            ):
                raise RuntimeError(
                    f"Updated index and metadata counts do not match "
                    f"(index.ntotal={staging_index.ntotal}, "
                    f"documents={len(new_documents)}, "
                    f"document_hashes={len(new_document_hashes)})."
                )

            # --- all checks succeeded; commit prepared state with rollback -
            self._commit_state(
                staging_index,
                new_documents,
                new_document_hashes,
                new_file_hashes,
            )

            logger.info(
                "Added %d document(s) to FAISS. Total vectors: %d.",
                len(documents),
                self.index.ntotal,
            )

    # ------------------------------------------------------------------
    # remove_document
    # ------------------------------------------------------------------

    def remove_document(self, file_hash: str) -> int:
        """
        Remove one indexed PDF (and every chunk that belongs to it).

        Only the vectors whose hash matches *file_hash* are removed; all
        other documents are preserved in place.  A copy of the FAISS index
        is modified and swapped in, and the original index is never mutated,
        so any failure leaves the existing store untouched.

        When the last chunk is removed the store is reset to the same empty
        state produced by load() on a clean first run (index is None).

        Parameters
        ----------
        file_hash : str
            SHA-256 digest of the PDF to remove.

        Returns
        -------
        int
            The number of document chunks removed.

        Raises
        ------
        TypeError
            If file_hash is not a string.
        ValueError
            If file_hash is not a valid SHA-256 digest or is not present.
        RuntimeError
            If the existing store is inconsistent or no chunks match.
        """
        with self._lock:
            self._validate_hash(file_hash)
            file_hash = file_hash.lower()

            self._check_existing_consistency()

            if file_hash not in self.file_hashes:
                raise ValueError("This PDF is not present in the vector store.")

            if self.index is None:
                raise RuntimeError("Vector store index is not initialized.")

            removed_indices = [
                i
                for i, h in enumerate(self.document_hashes)
                if h == file_hash
            ]
            if not removed_indices:
                raise RuntimeError(
                    "File hash is present but no matching document chunks exist."
                )

            removed_set = set(removed_indices)
            new_documents = [
                doc
                for i, doc in enumerate(self.documents)
                if i not in removed_set
            ]
            new_document_hashes = [
                h
                for i, h in enumerate(self.document_hashes)
                if i not in removed_set
            ]
            new_file_hashes = self.file_hashes - {file_hash}

            # --- build the updated index locally so self.index is untouched
            if not new_documents:
                # Nothing left: mirror load()'s clean-first-run empty state.
                staging_index = None
            else:
                # faiss.clone_index deep-copies; self.index is unaffected.
                staging_index = faiss.clone_index(self.index)
                removed_count = staging_index.remove_ids(
                    np.asarray(removed_indices, dtype=np.int64)
                )
                if removed_count != len(removed_indices):
                    raise RuntimeError(
                        f"FAISS removed {removed_count} vector(s) but "
                        f"{len(removed_indices)} were expected."
                    )
                if staging_index.ntotal != len(new_documents):
                    raise RuntimeError(
                        f"FAISS vector count ({staging_index.ntotal}) does not "
                        f"match the remaining document count "
                        f"({len(new_documents)})."
                    )

            if len(new_document_hashes) != len(new_documents):
                raise RuntimeError(
                    f"Updated document hash count does not match document count "
                    f"(documents={len(new_documents)}, "
                    f"document_hashes={len(new_document_hashes)})."
                )

            # --- all checks succeeded; commit prepared state with rollback -
            self._commit_state(
                staging_index,
                new_documents,
                new_document_hashes,
                new_file_hashes,
            )

            total_vectors = 0 if self.index is None else self.index.ntotal
            logger.info(
                "Removed %d chunk(s) for a document. Total vectors: %d.",
                len(removed_indices),
                total_vectors,
            )
            return len(removed_indices)

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    def _dense_search_indices(self, query: str, count: int) -> list[int]:
        """
        Return FAISS-ranked document indices for *query* (dense only).

        Performs exactly the same embedding validation and index search as
        the original dense-only ``search`` implementation.
        """
        query_vector = np.asarray(embed_query(query), dtype=np.float32)

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError("Query embedding has an invalid shape.")

        if query_vector.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match the index.")

        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding contains invalid numeric values.")

        _distances, indices = self.index.search(query_vector, count)
        return [int(i) for i in indices[0] if i >= 0]

    def _get_bm25(self):
        """
        Return the lazily-built BM25 index, rebuilding it after any store
        mutation. Raises RuntimeError on document-count inconsistency —
        an integrity error that must never be silently swallowed.
        """
        if self._bm25_cache is None:
            if self.index is None or self.index.ntotal != len(self.documents):
                raise RuntimeError(
                    "Cannot build BM25 index: index and document counts "
                    "do not match."
                )
            index = _BM25Index(self.documents, BM25_K1, BM25_B)
            if index.doc_count != len(self.documents):
                raise RuntimeError(
                    "BM25 index document count does not match the store."
                )
            self._bm25_cache = index
        return self._bm25_cache

    def _hybrid_search(self, query: str, k: int) -> list[Document]:
        """
        Dense + sparse retrieval fused with Reciprocal Rank Fusion.

        BM25 operational failures degrade gracefully to dense-only
        results; integrity errors (inconsistent store state) propagate.
        """
        self._check_existing_consistency()
        count = min(max(HYBRID_CANDIDATES, k), self.index.ntotal)
        dense_indices = self._dense_search_indices(query, count)

        sparse_results: list[tuple[int, float]] = []
        try:
            if BM25_STOPWORD_FILTER:
                query_tokens = _bm25_query_tokens(query)
            else:
                query_tokens = _bm25_tokens(query)
            if query_tokens:
                sparse_results = self._get_bm25().search(query_tokens, count)
        except RuntimeError:
            # Integrity failures must surface, not degrade silently.
            raise
        except Exception as exc:
            logger.warning(
                "BM25 retrieval failed; falling back to dense results only: %s",
                exc,
            )
            sparse_results = []

        extra_parts: list[int] = []
        if ACRONYM_DEFINITION_BOOST:
            acronyms = _definition_query_acronyms(query)
            if acronyms:
                extra_parts.extend(
                    _acronym_definition_rank(
                        acronyms,
                        dense_indices,
                        sparse_results,
                        self.documents,
                    )
                )
        if PAGE_CONTEXT_PROMOTION:
            base_order = _fused_index_order(
                _rrf_scores(dense_indices, sparse_results)
            )
            extra_parts.extend(
                _page_context_rank(
                    base_order, self.documents, PAGE_CONTEXT_TOP_M
                )
            )

        extra_ranked = None
        if extra_parts:
            seen: set[int] = set()
            extra_ranked = []
            for idx in extra_parts:
                if idx not in seen:
                    seen.add(idx)
                    extra_ranked.append(idx)

        fused = _fuse_rankings(
            dense_indices,
            sparse_results,
            self.documents,
            k,
            extra_ranked=extra_ranked,
        )
        return [self.documents[i] for i in fused]

    def search(
        self,
        query: str,
        k: int = TOP_K,
        *,
        method: str = "auto",
    ) -> list[Document]:
        """
        Return the k most relevant documents for a query.

        ``method`` selects the retrieval strategy:

        - ``"dense"``  — FAISS vector search only (original behaviour).
        - ``"hybrid"`` — dense FAISS + sparse BM25 fused with RRF.
        - ``"auto"``   — hybrid when ``HYBRID_RETRIEVAL`` is enabled,
          dense-only otherwise.
        """
        with self._lock:
            if not isinstance(query, str):
                raise TypeError("query must be a string.")

            if not query.strip():
                raise ValueError("query cannot be empty.")

            if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
                raise ValueError("k must be a positive integer.")

            if method not in ("auto", "dense", "hybrid"):
                raise ValueError(
                    f"method must be 'auto', 'dense', or 'hybrid', "
                    f"got {method!r}."
                )

            if self.index is None or self.index.ntotal == 0:
                raise ValueError("The vector store is empty. Add documents first.")

            use_hybrid = method == "hybrid" or (
                method == "auto" and HYBRID_RETRIEVAL
            )
            if use_hybrid:
                results = self._hybrid_search(query, k)
            else:
                count = min(k, self.index.ntotal)
                indices = self._dense_search_indices(query, count)
                results = [self.documents[i] for i in indices]

            logger.info("Retrieved %d document(s) for query.", len(results))
            return results

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> None:
        """
        Persist index and metadata with generation-based manifest safety.

        Write order
        -----------
        1. index.faiss   (temp → atomic replace)
        2. metadata.pkl  (temp → atomic replace)
        3. manifest.json (temp → atomic replace, written last)

        The manifest contains the SHA-256 digests of the two data files
        and an incrementing generation counter.  load() verifies both
        digests before accepting any data, so a crash between steps 1–3
        leaves the previous valid manifest in place and load() will
        correctly reject the partial set of new files.
        """
        with self._lock:
            if self.index is None:
                raise ValueError("Cannot save an empty, uninitialized index.")

            self._check_existing_consistency()

            VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

            generation = self._next_generation()

            metadata = {
                "documents": self.documents,
                "document_hashes": self.document_hashes,
                "file_hashes": sorted(self.file_hashes),
                "count": len(self.documents),
                "dimension": self.index.d,
            }

            index_temp = None
            metadata_temp = None
            manifest_temp = None

            try:
                # ---- write index to temp ---------------------------------
                with tempfile.NamedTemporaryFile(
                    dir=VECTOR_STORE_DIR, suffix=".faiss.tmp", delete=False
                ) as tmp:
                    index_temp = Path(tmp.name)
                faiss.write_index(self.index, str(index_temp))

                # ---- write metadata to temp ------------------------------
                with tempfile.NamedTemporaryFile(
                    dir=VECTOR_STORE_DIR, suffix=".pkl.tmp", delete=False
                ) as tmp:
                    metadata_temp = Path(tmp.name)
                with metadata_temp.open("wb") as fh:
                    pickle.dump(metadata, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    fh.flush()
                    os.fsync(fh.fileno())

                # ---- hash both temp files --------------------------------
                index_digest = _sha256_of_file(index_temp)
                metadata_digest = _sha256_of_file(metadata_temp)

                # ---- write manifest to temp ------------------------------
                manifest_payload = {
                    "generation": generation,
                    "index_sha256": index_digest,
                    "metadata_sha256": metadata_digest,
                }
                with tempfile.NamedTemporaryFile(
                    dir=VECTOR_STORE_DIR,
                    suffix=".json.tmp",
                    delete=False,
                    mode="w",
                    encoding="utf-8",
                ) as tmp:
                    manifest_temp = Path(tmp.name)
                    json.dump(manifest_payload, tmp, indent=2)
                    tmp.flush()
                    os.fsync(tmp.fileno())

                # ---- atomic replacements (data files first, manifest last)
                os.replace(index_temp, INDEX_PATH)
                index_temp = None

                os.replace(metadata_temp, METADATA_PATH)
                metadata_temp = None

                os.replace(manifest_temp, MANIFEST_PATH)
                manifest_temp = None

                logger.info(
                    "Saved FAISS index and metadata (generation=%d, %d vectors).",
                    generation,
                    self.index.ntotal,
                )

            except Exception as exc:
                raise RuntimeError(f"Failed to save vector store: {exc}") from exc

            finally:
                for temp_path in (index_temp, metadata_temp, manifest_temp):
                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # load
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Load and validate a previously saved vector store.

        Steps
        -----
        1. If none of the three persistence files exist, start empty.
        2. Require all three files to be present together.
        3. Read and validate the manifest.
        4. Hash the two data files and compare against the manifest.
           Reject if either digest does not match (partial/mixed save).
        5. Deserialise and structurally validate the metadata payload.
        6. Validate every stored Document's fields.
        7. Cross-check counts and dimension between metadata and index.
        8. Assign to instance state only after all checks pass.
        """
        with self._lock:
            index_exists = INDEX_PATH.exists()
            metadata_exists = METADATA_PATH.exists()
            manifest_exists = MANIFEST_PATH.exists()

            all_absent = not index_exists and not metadata_exists and not manifest_exists

            # ---- clean first run -----------------------------------------
            if all_absent:
                logger.info(
                    "No saved vector store found. Starting with an empty store."
                )
                self._commit_state(None, [], [], set())
                return

            # ---- all three must be present together ----------------------
            missing = [
                name
                for name, exists in (
                    ("index.faiss", index_exists),
                    ("metadata.pkl", metadata_exists),
                    ("manifest.json", manifest_exists),
                )
                if not exists
            ]
            if missing:
                raise RuntimeError(
                    f"Vector store is incomplete: {', '.join(missing)} "
                    f"{'is' if len(missing) == 1 else 'are'} missing. "
                    "Delete all store files and re-index your documents."
                )

            # ---- read and validate manifest ------------------------------
            manifest = _read_manifest(MANIFEST_PATH)
            expected_index_digest = manifest["index_sha256"]
            expected_metadata_digest = manifest["metadata_sha256"]
            generation = manifest["generation"]

            # ---- verify data-file digests --------------------------------
            actual_index_digest = _sha256_of_file(INDEX_PATH)
            if actual_index_digest != expected_index_digest:
                raise RuntimeError(
                    f"index.faiss digest mismatch (generation {generation}): "
                    "the file may have been modified or is from a different save. "
                    "Delete all store files and re-index your documents."
                )

            actual_metadata_digest = _sha256_of_file(METADATA_PATH)
            if actual_metadata_digest != expected_metadata_digest:
                raise RuntimeError(
                    f"metadata.pkl digest mismatch (generation {generation}): "
                    "the file may have been modified or is from a different save. "
                    "Delete all store files and re-index your documents."
                )

            # ---- load FAISS index ----------------------------------------
            try:
                loaded_index = faiss.read_index(str(INDEX_PATH))
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load FAISS index: {exc}"
                ) from exc

            # ---- load metadata -------------------------------------------
            try:
                with METADATA_PATH.open("rb") as fh:
                    metadata = pickle.load(fh)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load metadata: {exc}"
                ) from exc

            # ---- validate metadata structure -----------------------------
            if not isinstance(metadata, dict):
                raise ValueError("Stored metadata has an invalid format.")

            required = {"documents", "document_hashes", "file_hashes", "count", "dimension"}
            if not required.issubset(metadata):
                raise ValueError("Stored metadata is missing required fields.")

            documents = metadata["documents"]
            document_hashes = metadata["document_hashes"]
            file_hashes = metadata["file_hashes"]

            # ---- validate count and dimension types and values -----------
            raw_count = metadata["count"]
            raw_dimension = metadata["dimension"]

            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
                raise ValueError(
                    f"Stored metadata 'count' must be a positive integer, "
                    f"got {raw_count!r}."
                )

            if isinstance(raw_dimension, bool) or not isinstance(raw_dimension, int) or raw_dimension < 1:
                raise ValueError(
                    f"Stored metadata 'dimension' must be a positive integer, "
                    f"got {raw_dimension!r}."
                )

            if not isinstance(documents, list):
                raise ValueError("Stored documents field must be a list.")

            if not isinstance(document_hashes, list):
                raise ValueError("Stored document_hashes field must be a list.")

            if not isinstance(file_hashes, list):
                raise ValueError("Stored file_hashes field must be a list.")

            # ---- validate every Document ---------------------------------
            for i, doc in enumerate(documents):
                if not isinstance(doc, Document):
                    raise ValueError(
                        f"Stored item at index {i} is not a LangChain Document "
                        f"(got {type(doc).__name__})."
                    )
                _validate_document(doc, i)

            # ---- validate count consistency ------------------------------
            if raw_count != len(documents):
                raise ValueError(
                    f"Stored document count is inconsistent "
                    f"(count={raw_count}, documents={len(documents)}, "
                    f"document_hashes={len(document_hashes)})."
                )

            if len(document_hashes) != len(documents):
                raise ValueError(
                    f"Document hash count is inconsistent "
                    f"(index.ntotal={loaded_index.ntotal}, "
                    f"documents={len(documents)}, "
                    f"document_hashes={len(document_hashes)})."
                )

            # ---- validate hashes -----------------------------------------
            for h in document_hashes:
                self._validate_hash(h)

            for h in file_hashes:
                self._validate_hash(h)

            normalized_document_hashes = [h.lower() for h in document_hashes]
            expected_hashes = set(normalized_document_hashes)
            stored_hashes = {h.lower() for h in file_hashes}

            if expected_hashes != stored_hashes:
                raise ValueError("Stored file hashes do not match document hashes.")

            # ---- validate FAISS dimension (unconditional) ----------------
            if loaded_index.d <= 0:
                raise ValueError(
                    f"Loaded FAISS index has an invalid dimension ({loaded_index.d})."
                )

            if raw_dimension != loaded_index.d:
                raise ValueError("Stored embedding dimension does not match FAISS index.")

            # ---- cross-validate vector count -----------------------------
            if loaded_index.ntotal != len(documents):
                raise ValueError(
                    f"FAISS vector count ({loaded_index.ntotal}) does not match "
                    f"stored document count ({len(documents)}) "
                    f"(document_hashes={len(normalized_document_hashes)})."
                )

            # ---- assign only after all checks pass -----------------------
            self._commit_state(
                loaded_index,
                documents,
                normalized_document_hashes,
                stored_hashes,
            )

            logger.info(
                "Loaded vector store (generation=%d, %d vectors).",
                generation,
                self.index.ntotal,
            )
