"""
qa_chain.py
-----------
Retrieval-augmented question answering for the Financial Document
Intelligence System.

QAChain retrieves the most relevant document chunks from a VectorStore,
builds a grounded prompt, calls the Groq LLM, and returns a structured
result containing the answer text and programmatically derived source
citations.

The LLM is never trusted as the source of citation data.  Source
filename, page number, and excerpt are taken directly from the retrieved
LangChain Documents so they are always accurate and consistent.

Fallback behaviour
------------------
When the retrieved context does not contain enough information to answer
the question, the system prompt instructs the LLM to respond with the
exact phrase defined in FALLBACK_PHRASE.  answer() detects this phrase
in the response and signals the caller via the `is_fallback` field of
the returned dict rather than surfacing it as an error.
"""

import logging
import re
import unicodedata
from typing import Optional

from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq
from langchain_core.documents import Document

from src.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    MIN_CITATION_EVIDENCE_SCORE,
    PRUNE_UNMATCHED_CITATIONS,
    TOP_K,
)
from src.vector_store import VectorStore, _bm25_query_tokens, _bm25_tokens

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The exact phrase the LLM is instructed to return when the context is
# insufficient.  Defined here so the system prompt and the detection
# check always reference the same string.
FALLBACK_PHRASE = (
    "I cannot find enough information in the uploaded documents "
    "to answer this question."
)

# Number of characters kept as the excerpt for each source citation.
_EXCERPT_LENGTH = 300

# Maximum characters of same-page header context prepended to a
# continuation chunk. Bounds prompt growth while preserving table
# headings (scope labels, periods, "Columns:" lines) that chunking
# may have separated from the data rows they describe.
_PAGE_HEADER_EXCERPT_CHARS = 600

# ---------------------------------------------------------------------------
# Citation evidence scoring
# ---------------------------------------------------------------------------
#
# Excerpts are selected by weighted overlap between the question+answer and
# each retrieved chunk. Tokenisation reuses the retrieval normaliser so
# spaced figures ("48 , 057") and canonical figures ("48,057") match.
#
# Weight tiers:
#   - exact financial figures (canonical numeric tokens): strongest
#   - distinctive terms / statement labels (alpha, len >= 4): medium
#   - short tokens such as acronyms: weak but non-zero
#   - generic words, company references, and financial-year tokens: zero —
#     a page is never relevant merely for containing "2024" or "2025".

# Function words plus generic document terms that carry no discriminating
# evidence. Deliberately excludes terms like "standalone"/"consolidated"
# which ARE the distinguishing labels for financial-statement questions.
_GENERIC_EVIDENCE_TOKENS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "both",
    "by", "company", "each", "for", "from", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "no", "not", "of", "on",
    "or", "our", "per", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "under", "up", "upon", "vs",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "will", "with", "would", "year", "years", "you",
    "your", "value", "values", "total", "amount", "number", "numbers",
    "annual", "financial", "report", "reports", "statement", "statements",
})

# Canonical financial-year / bare-year tokens ("fy2024-2025", "2024-2025",
# "2024", "fy2024") are non-discriminative: nearly every chunk contains one.
_YEAR_TOKEN_RE = re.compile(r"^(?:fy)?(?:19|20)\d{2}(?:-\d{4})?$")

# Canonical numeric token emitted by the BM25 tokenizer, e.g. "48057",
# "-1075", "1075.5", or a preserved ambiguous grouping "1,5".
_FIGURE_TOKEN_RE = re.compile(r"^[-+]?\d[\d,.'’]*$")


def _is_weak_evidence(token: str) -> bool:
    """Return True for tokens that must not count as citation evidence."""
    return (
        len(token) < 2
        or token in _GENERIC_EVIDENCE_TOKENS
        or _YEAR_TOKEN_RE.match(token) is not None
    )


def _evidence_weight(token: str) -> int:
    """Weight of a single evidence token (0 = non-discriminative)."""
    if _is_weak_evidence(token):
        return 0
    if _FIGURE_TOKEN_RE.match(token):
        # Figures with at least four digits are the strongest evidence;
        # tiny numbers ("48", "7") are too common to be discriminating.
        digits = sum(c.isdigit() for c in token)
        return 5 if digits >= 4 else 1
    return 2 if len(token) >= 4 else 1


def _evidence_terms(question: str, answer: str) -> dict:
    """
    Build the weighted evidence map for a Q&A pair.

    Uses the query-side tokenizer so stopwords are removed and known
    acronyms (e.g. PAT) are expanded with their literal terms.
    """
    terms: dict[str, int] = {}
    for token in _bm25_query_tokens(f"{question}\n{answer}"):
        weight = _evidence_weight(token)
        if weight:
            terms[token] = max(terms.get(token, 0), weight)
    return terms


def _evidence_score(text: str, evidence: dict) -> int:
    """Weighted count of evidence terms present in *text*."""
    if not evidence:
        return 0
    tokens = set(_bm25_tokens(text))
    return sum(w for token, w in evidence.items() if token in tokens)


# Generic financial-statement vocabulary that must not establish "direct"
# citation evidence on its own. These labels saturate annual reports — a
# chunk containing "consolidated" or "profit" is not thereby supporting the
# specific figures asked for. Direct evidence requires either an exact
# figure match or a distinctive term the user actually typed.
_DIRECT_ANCHOR_EXCLUSIONS = frozenset({
    "consolidated", "standalone", "crore", "cr", "profit", "profits",
    "tax", "taxes", "income", "revenue", "earning", "earnings",
    "margin", "sale", "sales", "expense", "expenses", "expenditure",
    "asset", "assets", "liability", "liabilities", "equity", "cash",
    "flow", "flows", "ratio", "growth", "pat", "eps", "ebitda", "ebit",
    "dividend", "dividends", "share", "shares", "stock", "price",
    "cost", "value", "total", "net", "gross", "operating",
})

# Generic structural adverbs describing how the answer is organised rather
# than what the documents contain. They are literal question words but carry
# no domain evidence, so they must never anchor "direct" citations.
_DIRECT_ANCHOR_ADVERBS = frozenset({
    "separately", "respectively", "following", "above", "below",
})


def _question_anchor_terms(question: str) -> set:
    """
    Strong evidence tokens literally present in the user's question.

    A token qualifies only when it is a real word of the question text —
    this automatically excludes acronym-expansion terms the user never
    typed (e.g. "profit"/"after"/"tax" injected for "PAT") and tokenizer
    artifacts produced by letter-spaced text (e.g. "patfor", "wastcss"),
    none of which appear as standalone words in the question.
    """
    normalized = unicodedata.normalize("NFKC", question).lower()
    literal_words = set(re.findall(r"[a-z0-9]+", normalized))
    return {
        token
        for token in _bm25_query_tokens(question)
        if _evidence_weight(token) >= 2
        and token in literal_words
        and token not in _DIRECT_ANCHOR_EXCLUSIONS
        and token not in _DIRECT_ANCHOR_ADVERBS
    }


def _leading_excerpt(text: str) -> str:
    """Legacy excerpt: the leading characters of the chunk, verbatim."""
    excerpt = text.strip()
    if len(excerpt) > _EXCERPT_LENGTH:
        excerpt = excerpt[:_EXCERPT_LENGTH].rstrip() + "…"
    return excerpt


def _slice_long_line(line: str, evidence: dict) -> str:
    """
    Verbatim <=_EXCERPT_LENGTH slice of an over-long line, centred on the
    first distinctive evidence term when one can be located.
    """
    budget = _EXCERPT_LENGTH - 2  # room for ellipsis markers
    anchors = [
        t for t in evidence
        if _evidence_weight(t) >= 2 and not _FIGURE_TOKEN_RE.match(t)
    ]
    pos = -1
    lower = line.lower()
    for token in sorted(anchors, key=len, reverse=True):
        found = lower.find(token)
        if found >= 0:
            pos = found
            break
    if pos < 0:
        return line[:budget].rstrip() + "…"
    half = budget // 2
    start = max(0, min(pos - half, len(line) - budget))
    end = min(len(line), start + budget)
    excerpt = line[start:end].strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(line) else ""
    return prefix + excerpt + suffix


def _evidence_excerpt(text: str, evidence: dict) -> str:
    """
    Return a verbatim <=_EXCERPT_LENGTH excerpt centred on the strongest
    evidence region of *text*.

    The text is split into lines; the line with the highest weighted
    evidence score anchors the window, which then expands to neighbouring
    lines (preferring following lines, where table rows continue) until
    the character budget is reached. Text is never rewritten — only real
    substrings are returned, with ellipsis markers when truncated.
    """
    stripped = text.strip()
    lines = stripped.split("\n")
    if len(lines) <= 1 or not evidence:
        return _leading_excerpt(stripped) if not evidence else _slice_or_lead(stripped, evidence)

    scored = [
        (_evidence_score(line, evidence), -i) for i, line in enumerate(lines)
    ]
    best_score = max(s for s, _ in scored)
    if best_score <= 0:
        return _leading_excerpt(stripped)
    best_i = max(range(len(lines)), key=lambda i: (scored[i][0], scored[i][1]))

    start = best_i
    end = best_i + 1
    used = len(lines[best_i].strip())
    budget = _EXCERPT_LENGTH

    # Expand forward first (table rows continue downward), then backward.
    while end < len(lines):
        add = len(lines[end].strip()) + 1
        if used + add > budget - 2:
            break
        used += add
        end += 1
    while start > 0:
        add = len(lines[start - 1].strip()) + 1
        if used + add > budget - 2:
            break
        used += add
        start -= 1

    body = "\n".join(line.strip() for line in lines[start:end]).strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(lines) else ""
    room = _EXCERPT_LENGTH - len(prefix) - len(suffix)
    if len(body) > room:
        body = body[:room].rstrip()
    return prefix + body + suffix


def _slice_or_lead(text: str, evidence: dict) -> str:
    """Excerpt for single-line or evidence-scored text."""
    score = _evidence_score(text, evidence)
    if score <= 0:
        return _leading_excerpt(text)
    if len(text) <= _EXCERPT_LENGTH:
        return text.strip()
    return _slice_long_line(text, evidence)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

# answer()  returns a plain dict with this structure:
#
#   {
#       "answer"      : str,   — the LLM's answer text, or FALLBACK_PHRASE
#       "sources"     : list[  — one entry per unique (source, page) pair
#           {
#               "source"  : str,   — PDF filename
#               "page"    : int,   — 1-indexed page number
#               "excerpt" : str,   — leading characters of the chunk text
#           }
#       ],
#       "is_fallback" : bool,  — True when the answer is the fallback phrase
#   }


# ---------------------------------------------------------------------------
# QAChain
# ---------------------------------------------------------------------------

class QAChain:
    """
    Retrieval-augmented question answering backed by Groq.

    Parameters
    ----------
    vector_store : VectorStore
        A populated VectorStore instance.  answer() will call
        vector_store.search() to retrieve relevant chunks.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        if not isinstance(vector_store, VectorStore):
            raise TypeError(
                f"vector_store must be a VectorStore instance, "
                f"got {type(vector_store).__name__}."
            )
        self._vector_store = vector_store
        self._client: Optional[Groq] = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> Groq:
        """
        Return the shared Groq client, creating it on first call.

        Deferred initialisation ensures no API validation happens at
        import time and no key material is touched until answer() is
        actually called.

        Raises
        ------
        RuntimeError
            If GROQ_API_KEY is not set in the environment.
        """
        if self._client is None:
            if not GROQ_API_KEY:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. "
                    "Add it to your .env file: GROQ_API_KEY=your_key_here"
                )
            # The key is passed directly to the SDK and never logged.
            self._client = Groq(api_key=GROQ_API_KEY)
            logger.info("Groq client initialised (model: %s).", GROQ_MODEL)
        return self._client

    def _page_header_excerpt(self, doc: Document) -> Optional[str]:
        """
        Return a bounded excerpt of the page's FIRST chunk when ``doc``
        is a continuation chunk of the same (source, page).

        Chunking can separate a table's header rows (scope labels such as
        Standalone/Consolidated, period headings, "Columns:" lines) from
        the data rows they describe. Prepending the page-leading excerpt
        restores that context for the LLM without changing retrieval,
        citations, or the documents themselves.

        Returns None when the page has a single chunk, when ``doc`` is
        already the first chunk, or when metadata is missing/invalid.
        """
        source = doc.metadata.get("source")
        page = doc.metadata.get("page")
        if (
            not isinstance(source, str)
            or not isinstance(page, int)
            or isinstance(page, bool)
        ):
            return None

        siblings = [
            d
            for d in self._vector_store.documents
            if d.metadata.get("source") == source
            and d.metadata.get("page") == page
        ]
        if len(siblings) <= 1 or siblings[0] is doc:
            return None

        header = siblings[0].page_content.strip()
        if not header:
            return None
        return header[:_PAGE_HEADER_EXCERPT_CHARS]

    def _build_context(self, docs: list) -> str:
        """
        Format retrieved documents into a numbered context block.

        Each entry includes the source filename, page number, and the
        full chunk text so the LLM has precise, attributable information.
        Continuation chunks additionally receive a bounded excerpt of
        their page's first chunk ("Page header context") so table
        headings are not lost to chunk boundaries; the excerpt is added
        at most once per (source, page).

        Parameters
        ----------
        docs : list[Document]
            Documents returned by VectorStore.search().

        Returns
        -------
        str
            A multi-line string ready for injection into the prompt.
        """
        parts = []
        seen_pages: set[tuple] = set()
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            block = f"[{i}] Source: {source} | Page: {page}\n"
            page_key = (source, page)
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                excerpt = self._page_header_excerpt(doc)
                if excerpt:
                    block += f"Page header context:\n{excerpt}\n\n"
            block += doc.page_content.strip()
            parts.append(block)
        return "\n\n".join(parts)

    @staticmethod
    def _build_sources(
        docs: list,
        question: Optional[str] = None,
        answer: Optional[str] = None,
    ) -> list[dict]:
        """
        Build the sources list from retrieved Documents.

        Chunks are grouped by (source, page) so exactly one citation is
        emitted per page. When *question* and *answer* are supplied, the
        chunk with the strongest weighted evidence overlap is selected
        (rather than simply the first retrieved chunk) and the excerpt is
        a verbatim window around the strongest evidence region — so a
        split table's data rows are cited instead of boilerplate headers.
        With ``PRUNE_UNMATCHED_CITATIONS`` enabled, pages whose chunks
        share no meaningful evidence terms with the Q&A are omitted;
        borderline overlaps are always retained.

        Parameters
        ----------
        docs : list[Document]
            Documents returned by VectorStore.search().
        question : str, optional
            The user's question, used to score citation evidence.
        answer : str, optional
            The generated answer, used to score citation evidence.

        Returns
        -------
        list[dict]
            Each dict has keys "source" (str), "page" (int), and
            "excerpt" (str).  Order matches first-seen retrieval order
            after deduplication.
        """
        groups: dict[tuple, list] = {}
        order: list[tuple] = []
        for doc in docs:
            key = (
                doc.metadata.get("source", "unknown"),
                doc.metadata.get("page", 0),
            )
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(doc)

        use_evidence = bool(question) and bool(answer)
        evidence = (
            _evidence_terms(question, answer) if use_evidence else {}
        )
        anchors = (
            _question_anchor_terms(question) if use_evidence else set()
        )
        figure_terms = {
            token for token, weight in evidence.items() if weight >= 5
        }

        # Phase 1 — pick the best-evidence chunk per (source, page) group.
        candidates: list[dict] = []
        for key in order:
            group = groups[key]
            if use_evidence:
                best_i = max(
                    range(len(group)),
                    key=lambda i: (
                        _evidence_score(group[i].page_content, evidence),
                        -i,
                    ),
                )
                best = group[best_i]
                best_tokens = set(_bm25_tokens(best.page_content))
                score = sum(
                    w
                    for token, w in evidence.items()
                    if token in best_tokens
                )
                is_direct = bool(
                    best_tokens & figure_terms
                    or best_tokens & anchors
                )
            else:
                best = group[0]
                score = 0
                is_direct = False
            candidates.append(
                {
                    "key": key,
                    "best": best,
                    "score": score,
                    "is_direct": is_direct,
                }
            )

        # Phase 2 — pruning (only when evidence scoring is active).
        kept = candidates
        if use_evidence and PRUNE_UNMATCHED_CITATIONS:
            kept = [c for c in candidates if c["score"] > 0]
            meaningful = any(
                c["score"] >= MIN_CITATION_EVIDENCE_SCORE for c in kept
            )
            if meaningful:
                # Below-threshold citations are dropped only when stronger
                # evidence exists elsewhere; direct citations always count
                # as meaningful and are never threshold-pruned.
                kept = [
                    c
                    for c in kept
                    if c["score"] >= MIN_CITATION_EVIDENCE_SCORE
                    or c["is_direct"]
                ]
            # Within each source document, related-only citations are
            # removed when a directly supporting citation exists. Sources
            # with no direct citation keep all their meaningful entries,
            # preserving citations for qualitative questions.
            direct_sources = {
                c["key"][0] for c in kept if c["is_direct"]
            }
            kept = [
                c
                for c in kept
                if c["is_direct"] or c["key"][0] not in direct_sources
            ]

        sources: list[dict] = []
        for c in kept:
            if use_evidence:
                excerpt = _evidence_excerpt(
                    c["best"].page_content, evidence
                )
            else:
                excerpt = _leading_excerpt(c["best"].page_content.strip())
            sources.append(
                {
                    "source": c["key"][0],
                    "page": c["key"][1],
                    "excerpt": excerpt,
                }
            )

        return sources

    def _build_messages(self, question: str, context: str) -> list[dict]:
        """
        Build the messages list for the Groq chat completion call.

        The system prompt establishes the grounding rules.  The user
        message contains the context block followed by the question,
        keeping the structure clear for the model.

        Parameters
        ----------
        question : str
            The user's question.
        context : str
            The formatted context string from _build_context().

        Returns
        -------
        list[dict]
            A two-element list: system message then user message.
        """
        system_prompt = (
            "You are a precise financial document analyst. "
            "Answer questions using ONLY the information provided in the "
            "context below. Do not use any external knowledge or make "
            "assumptions beyond what is explicitly stated in the context.\n\n"
            "Rules:\n"
            "1. Base every statement strictly on the provided context.\n"
            "2. If the context does not contain enough information to answer "
            "the question fully and accurately, respond with this exact "
            f'phrase and nothing else: "{FALLBACK_PHRASE}"\n'
            "3. Do not invent financial figures, dates, names, or any other "
            "facts.\n"
            "4. Do not add a sources section to your answer. Sources are "
            "handled separately.\n"
            "5. When a table's column headings are missing, truncated, or "
            "ambiguous (for example, you cannot tell which figure belongs "
            "to 'standalone' versus 'consolidated' or to which financial "
            "year), state the row label and page but do NOT assign a "
            "scope or period to the figure."
        )

        user_message = (
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(self, question: str, k: int = TOP_K) -> dict:
        """
        Answer a question grounded in the indexed documents.

        Parameters
        ----------
        question : str
            Non-empty question string from the user.
        k : int
            Number of chunks to retrieve from the vector store.
            Defaults to TOP_K from config.

        Returns
        -------
        dict with keys:
            "answer"      : str   — LLM answer or FALLBACK_PHRASE.
            "sources"     : list  — source dicts (source, page, excerpt).
                                    Empty list when is_fallback is True.
            "is_fallback" : bool  — True if the context was insufficient.

        Raises
        ------
        TypeError
            If question is not a string or k is not an int.
        ValueError
            If question is empty or whitespace-only, or k < 1.
        RuntimeError
            If GROQ_API_KEY is missing, the Groq API returns an
            authentication error, a connection error, or any other
            unexpected API failure.
        """
        # --- validate question --------------------------------------------
        if not isinstance(question, str):
            raise TypeError(
                f"question must be a string, got {type(question).__name__}."
            )
        if not question.strip():
            raise ValueError("question must not be empty or whitespace-only.")

        # --- validate k ---------------------------------------------------
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"k must be an int, got {type(k).__name__}.")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}.")

        # --- retrieve relevant chunks ------------------------------------
        logger.info("Retrieving %d chunk(s) for question.", k)
        try:
            docs = self._vector_store.search(question, k=k)
        except ValueError as exc:
            # Re-raise with context so the caller gets a clear message
            # (e.g. "vector store is empty").
            raise ValueError(
                f"Document retrieval failed: {exc}"
            ) from exc

        if not docs:
            # search() returned an empty list — no relevant chunks found.
            logger.warning("No chunks retrieved for question.")
            return {
                "answer": FALLBACK_PHRASE,
                "sources": [],
                "is_fallback": True,
            }

        # --- validate retrieved documents --------------------------------
        # Verify every item before building the context or sources.  A
        # corrupt or incomplete Document here would produce misleading
        # citations, so we reject the whole result with a clear message.
        for i, doc in enumerate(docs):
            if not isinstance(doc, Document):
                raise ValueError(
                    f"Retrieved item at index {i} is not a LangChain Document "
                    f"(got {type(doc).__name__})."
                )
            if not isinstance(doc.page_content, str) or not doc.page_content.strip():
                raise ValueError(
                    f"Retrieved document at index {i} has empty or "
                    "whitespace-only page_content."
                )
            if not isinstance(doc.metadata, dict):
                raise ValueError(
                    f"Retrieved document at index {i} has a non-dict metadata field."
                )
            source = doc.metadata.get("source")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(
                    f"Retrieved document at index {i} has a missing or "
                    "empty metadata 'source'."
                )
            page = doc.metadata.get("page")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError(
                    f"Retrieved document at index {i} has an invalid metadata "
                    f"'page' value (got {page!r}). Expected a positive integer."
                )

        # --- build context and prompt ------------------------------------
        context = self._build_context(docs)
        messages = self._build_messages(question.strip(), context)

        # --- call Groq API -----------------------------------------------
        client = self._get_client()

        logger.info(
            "Calling Groq API (model=%s, chunks=%d).", GROQ_MODEL, len(docs)
        )
        try:
            completion = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.0,  # deterministic: factual Q&A
                max_tokens=1024,
            )
        except AuthenticationError as exc:
            raise RuntimeError(
                "Groq API authentication failed. "
                "Check that GROQ_API_KEY in your .env file is correct."
            ) from exc
        except APIConnectionError as exc:
            raise RuntimeError(
                "Could not connect to the Groq API. "
                "Check your internet connection and try again."
            ) from exc
        except APIStatusError as exc:
            raise RuntimeError(
                f"Groq API returned an error (HTTP {exc.status_code}). "
                "Please try again later."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"An unexpected error occurred while calling the Groq API: "
                f"{type(exc).__name__}. Please try again."
            ) from exc

        # --- extract answer text -----------------------------------------
        raw_answer = completion.choices[0].message.content or ""
        answer_text = raw_answer.strip()

        if not answer_text:
            raise RuntimeError(
                "Groq returned an empty response. "
                "The model may be unavailable or the request may have been "
                "truncated. Please try again."
            )

        logger.info("Groq API call succeeded.")

        # --- detect fallback ---------------------------------------------
        # Normalise both sides by lower-casing and stripping a trailing
        # period before comparing.  This tolerates minor formatting
        # variations (e.g. the model appending a period) without altering
        # the canonical FALLBACK_PHRASE that is returned to the caller.
        def _normalise(text: str) -> str:
            return text.strip().rstrip(".").strip().lower()

        is_fallback = _normalise(answer_text) == _normalise(FALLBACK_PHRASE)

        # Sources are derived from retrieved docs, never from LLM output.
        # Return an empty sources list when the LLM signals no information
        # was found, to avoid showing citations for a non-answer.
        sources = (
            []
            if is_fallback
            else self._build_sources(
                docs, question=question.strip(), answer=answer_text
            )
        )

        return {
            "answer": answer_text,
            "sources": sources,
            "is_fallback": is_fallback,
        }
