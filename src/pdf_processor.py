"""
pdf_processor.py
----------------
Loads a PDF file from disk and extracts its text page by page.

Each page becomes a LangChain Document carrying:
  - page_content : the extracted text for that page
  - metadata     : {"source": "filename.pdf", "page": <1-indexed int>}

The metadata fields are the foundation for source citations throughout
the rest of the pipeline. Every downstream module relies on them being
present and accurate, so errors are raised explicitly rather than
silently skipped.

Table awareness
---------------
Financial reports are table-heavy. Plain text extraction flattens tables,
detaching labels from their values and losing the year / scope column
headers. When the optional ``pdfplumber`` library is installed, detected
tables are serialised into readable structured text (headers kept next to
their values) and their text is removed from the page's plain text so the
same content is never stored twice. If ``pdfplumber`` is unavailable or
fails, the module transparently falls back to the original pypdf text
extraction, so importing and using this module never requires it.
"""

import logging
import math
import re
from pathlib import Path
from typing import Optional, Union

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

# ``pdfplumber`` is an optional dependency used only for table extraction.
# It is imported defensively so that a missing install degrades to plain
# pypdf extraction instead of breaking the whole pipeline.
try:  # pragma: no cover - trivial import guard
    import pdfplumber
except ImportError:  # pragma: no cover - only hit when not installed
    pdfplumber = None

_PDFPLUMBER_AVAILABLE: bool = pdfplumber is not None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Table extraction configuration
# ---------------------------------------------------------------------------
# All table-detection and validation knobs live here so behaviour can be tuned
# without touching the extraction pipeline. No single hard gate ("60% numeric cells")
# is used: a candidate must pass structural hard gates *and* a weighted
# table-likeness score. Financial tables score high on the numeric signal;
# non-financial tables (people, glossaries, lists) score high on the
# label-column / header / consistency signals.

TABLE_CONFIG: dict = {
    # Content-region crop (points) applied to each page edge before
    # detection. Removes page frames, running headers/footers and decorative
    # borders that pdfplumber's "lines" strategy would otherwise turn into
    # table candidates.
    "content_margin": 8.0,
    # Bounding-box IoU above which two candidates are considered duplicates.
    "iou_threshold": 0.5,
    # --- Hard structural gates (fail fast with a rejection reason) ---
    "min_rows": 2,
    "min_cols": 2,
    "min_cells": 4,
    # Fraction of cells that must be non-empty.
    "min_cell_fill": 0.30,
    # Reject a candidate whose bbox covers almost the whole page (a
    # page frame / decorative layout rather than a real table).
    "max_page_coverage": 0.95,
    # Coefficient of variation of row lengths; tables have consistent
    # columns, paragraphs/narrative boxes do not.
    "max_row_length_cv": 0.60,
    # --- Prose-heavy rejection (glossary / Term-Definition layouts) ---
    # A cell is considered "prose" when it is longer than this many
    # characters. When more than ``max_prose_cell_ratio`` of non-empty cells are
    # prose, the candidate is rejected as glossary-like. Both thresholds are
    # configurable so text-heavy but short-value tables are still accepted.
    "prose_cell_max_len": 60,
    "max_prose_cell_ratio": 0.30,
    # --- Soft table-likeness score threshold (0..1) ---
    "min_table_score": 0.25,
    # Weights for the four score components.
    "numeric_score_weight": 0.40,
    "label_score_weight": 0.30,
    "header_score_weight": 0.15,
    "consistency_score_weight": 0.15,
    # Far-edge tolerance (points) used ONLY by merged-cell geometry
    # reconstruction when validating that a physical cell's x1/bottom lands
    # on a grid boundary. Independent of snap_tolerance (gridline membership)
    # and of the float EPS used for overlap tests.
    "span_tolerance": 1.5,
    # --- Text-strategy (borderless) candidate gates ---
    # Borderless detection has no geometric anchor, so narrative pages can
    # be reflowed into pseudo-table grids. These gates apply ONLY to
    # candidates produced by the "text" strategy; "lines" and legacy
    # candidates are unaffected.
    # Max fraction of the page area a text candidate's bbox may cover.
    "text_max_page_coverage": 0.50,
    # Minimum table-likeness score required of text candidates (the generic
    # "min_table_score" remains the floor for ruled/legacy candidates).
    "text_min_table_score": 0.40,
    # Max fraction of non-empty cells that may be tiny fragments (<=2
    # alphanumeric characters) — justified prose splits words into shards.
    "max_tiny_fragment_ratio": 0.30,
    # Min fraction of non-empty cells that are numeric or complete word
    # tokens — genuine tables have structured cells, fragment grids do not.
    "min_coherent_cell_ratio": 0.50,
    # Fraction of a smaller candidate's bbox that must lie inside another
    # candidate's bbox before containment pruning considers them nested.
    "containment_ratio": 0.90,
}

# Explicit pdfplumber settings for the two detection passes. Nothing relies on
# pdfplumber's defaults; both passes are always run and the candidates merged.
_RULED_TABLE_SETTINGS: dict = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 3,
    "join_tolerance": 3,
    "intersection_tolerance": 3,
    "min_words_vertical": 3,
    "min_words_horizontal": 1,
}

_BORDERLESS_TABLE_SETTINGS: dict = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "snap_tolerance": 3,
    "join_tolerance": 3,
    "intersection_tolerance": 3,
    "text_x_tolerance": 3,
    "text_y_tolerance": 3,
    "min_words_vertical": 2,
    "min_words_horizontal": 1,
}


# ---------------------------------------------------------------------------
# Table extraction helpers
# ---------------------------------------------------------------------------

def _clean_rows_with_index(rows: list) -> tuple[list[list[str]], list[int]]:
    """
    Normalise cells to stripped strings and drop fully-empty rows.

    Returns the cleaned rows plus the index of each surviving row in the
    input, so callers can align auxiliary per-row data (e.g. the merged-cell
    occupancy grid) with the cleaned output.
    """
    cleaned: list[list[str]] = []
    kept: list[int] = []
    for idx, row in enumerate(rows or []):
        if row is None:
            continue
        norm = ["" if cell is None else str(cell).strip() for cell in row]
        if any(norm):
            cleaned.append(norm)
            kept.append(idx)
    return cleaned, kept


def _clean_rows(rows: list) -> list[list[str]]:
    """Normalise cells to stripped strings and drop fully-empty rows."""
    return _clean_rows_with_index(rows)[0]


def _pad_rows(rows: list[list[str]]) -> list[list[str]]:
    """Right-pad every row to the widest row so indexing is safe."""
    if not rows:
        return []
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows]


def _is_numeric(cell: str) -> bool:
    """Return True for a cell that looks like a number (with commas, %, parens)."""
    if not cell:
        return False
    text = cell.strip().replace(",", "").replace("%", "")
    # Strip surrounding parentheses used for negative numbers, e.g. "(120)".
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    text = text.replace(" ", "")
    if not text:
        return False
    if text in {"-", "—", "–", "n/a", "N/A", "NA", "na"}:
        return False
    try:
        float(text)
        return True
    except ValueError:
        return False


def _bbox_area(bbox: tuple) -> float:
    x0, top, x1, bottom = bbox
    return max(0.0, float(x1) - float(x0)) * max(0.0, float(bottom) - float(top))


def _iou(a: tuple, b: tuple) -> float:
    """Intersection-over-union of two (x0, top, x1, bottom) boxes."""
    ax0, atop, ax1, abottom = (float(v) for v in a)
    bx0, btop, bx1, bbottom = (float(v) for v in b)
    ix0 = max(ax0, bx0)
    itop = max(atop, btop)
    ix1 = min(ax1, bx1)
    ibottom = min(abottom, bbottom)
    inter = max(0.0, ix1 - ix0) * max(0.0, ibottom - itop)
    union = _bbox_area(a) + _bbox_area(b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def _content_bbox(plumber_page) -> tuple:
    """Return the page bbox shrunk by the configured content margin."""
    margin = float(TABLE_CONFIG["content_margin"])
    width = float(getattr(plumber_page, "width", 0.0) or 0.0)
    height = float(getattr(plumber_page, "height", 0.0) or 0.0)
    x0 = min(margin, width / 2.0)
    top = min(margin, height / 2.0)
    x1 = max(width - margin, x0)
    bottom = max(height - margin, top)
    return (x0, top, x1, bottom)


def _crop_to_content(plumber_page):
    """Return a view of the page cropped to the content region, or the page."""
    try:
        return plumber_page.within_bbox(_content_bbox(plumber_page))
    except Exception:
        # Older pdfplumber builds or doubles may not support within_bbox; fall
        # back to the original page rather than aborting detection.
        return plumber_page


def _candidate_parts(candidate) -> tuple:
    """
    Unwrap a table candidate into ``(table, snap_tolerance, strategy)``.

    ``snap_tolerance`` is a float or None; ``strategy`` is ``"lines"``,
    ``"text"``, or None for two-element tuples and bare table objects
    (tests/legacy callers), which bypass strategy-specific validation.
    """
    if isinstance(candidate, tuple):
        if len(candidate) == 3:
            table, tolerance, strategy = candidate
        elif len(candidate) == 2:
            table, tolerance = candidate
            strategy = None
        else:
            return candidate, None, None
        try:
            return table, float(tolerance), strategy
        except (TypeError, ValueError):
            return table, None, strategy
    return candidate, None, None


def _candidate_tables(plumber_page) -> list:
    """
    Run the ruled and borderless detection passes and combine candidates.

    Each pass is wrapped so a failure in one strategy never disables the
    other. Candidates are ``(table, snap_tolerance, strategy)`` triples:
    the tolerance is read from the SAME settings dict that produced the
    table, and ``strategy`` is ``"lines"`` or ``"text"`` so validation can
    apply strategy-specific gates. The pdfplumber Table object is never
    modified.
    """
    candidates: list = []
    work_page = _crop_to_content(plumber_page)
    for settings, strategy in (
        (_RULED_TABLE_SETTINGS, "lines"),
        (_BORDERLESS_TABLE_SETTINGS, "text"),
    ):
        try:
            found = work_page.find_tables(table_settings=settings)
        except Exception as exc:
            logger.warning("Table detection pass failed: %s", exc)
            continue
        if found:
            try:
                snap_tol = float(settings.get("snap_tolerance"))
            except (TypeError, ValueError):
                snap_tol = None
            for table in found:
                candidates.append((table, snap_tol, strategy))
    return candidates


def _dedupe_tables(candidates: list) -> list:
    """Merge duplicate candidates by bbox IoU, keeping the larger one."""
    threshold = float(TABLE_CONFIG["iou_threshold"])
    kept: list = []
    for cand in candidates:
        table, _tol, _strategy = _candidate_parts(cand)
        bbox = getattr(table, "bbox", None)
        if not bbox:
            kept.append(cand)
            continue
        duplicate_of = None
        for idx, existing in enumerate(kept):
            e_table, _t0, _s0 = _candidate_parts(existing)
            ebox = getattr(e_table, "bbox", None)
            if not ebox:
                continue
            if _iou(tuple(bbox), tuple(ebox)) >= threshold:
                duplicate_of = idx
                break
        if duplicate_of is None:
            kept.append(cand)
        else:
            # Prefer the candidate covering more area (usually the richer pass).
            e_table, _t, _s = _candidate_parts(kept[duplicate_of])
            ebox = getattr(e_table, "bbox", None) or (0, 0, 0, 0)
            if _bbox_area(tuple(bbox)) > _bbox_area(tuple(ebox)):
                kept[duplicate_of] = cand
    return kept


def _bbox_containment(inner, outer) -> float:
    """
    Fraction of ``inner``'s bbox area that lies inside ``outer``.

    0.0 when either bbox is malformed, non-overlapping, or ``inner`` is
    larger than ``outer``; 1.0 when inner is fully inside outer.
    """
    try:
        ia = _bbox_area(tuple(inner))
        oa = _bbox_area(tuple(outer))
        if ia <= 0 or oa <= 0 or oa < ia:
            return 0.0
        ix0, iy0, ix1, iy1 = (float(v) for v in inner)
        ox0, oy0, ox1, oy1 = (float(v) for v in outer)
        iw = max(0.0, min(ix1, ox1) - max(ix0, ox0))
        ih = max(0.0, min(iy1, oy1) - max(iy0, oy0))
        inter = iw * ih
        if inter <= 0:
            return 0.0
        return inter / ia
    except Exception:
        return 0.0


def _prune_contained_candidates(
    validated: list[tuple],
) -> tuple[list[tuple], list[tuple]]:
    """
    Remove validated candidates substantially contained inside another.

    ``validated`` holds ``(table, strategy, bbox, rows, snap_tolerance)``
    tuples in detection order. For every ordered pair where candidate
    ``inner`` is >= ``containment_ratio`` inside candidate ``outer``:

    - different strategies: the ``"text"`` candidate is dropped, whichever
      side it is on — ruled edges are geometric evidence while text grids
      are speculative reflows, so the borderless member loses even when it
      is the larger container;
    - same strategy: the smaller (contained) candidate is dropped,
      consistent with the IoU dedup bias — but only when the outer is
      strictly larger, so equal boxes never eliminate each other.

    A candidate is never dropped merely because another is larger: the
    >=90% containment requirement (``containment_ratio``) means a genuine
    table that merely overlaps a bigger neighbour is preserved, and a
    rejected candidate can never appear here at all.
    """
    kept: list = list(validated)
    dropped: list[tuple] = []
    threshold = _config_float("containment_ratio", 0.90)
    n = len(kept)

    def _drop(idx: int, reason: str) -> None:
        table, strategy, bbox, _rows, _tol = kept[idx]
        kept[idx] = None
        dropped.append((table, reason))
        logger.info(
            "Table candidate dropped: strategy=%s bbox=%s reason=%s",
            strategy, bbox, reason,
        )

    for outer in range(n):
        if kept[outer] is None:
            continue
        _ot, os_, ob, _or, _otol = kept[outer]
        o_area = _bbox_area(ob)
        for inner in range(n):
            if inner == outer or kept[inner] is None:
                continue
            _it, is_, ib, _ir, _itol = kept[inner]
            if _bbox_containment(ib, ob) < threshold:
                continue
            if os_ != is_:
                # Prefer "lines": drop the text-strategy member of the pair.
                victim = inner if is_ == "text" else outer
                if kept[victim] is None:
                    continue
                _vt, vs, vb, _vr, _vtol = kept[victim]
                _drop(
                    victim,
                    f"contained_in:{vs}_within_{os_ if victim == inner else is_}",
                )
                if victim == outer:
                    break  # outer was dropped; stop scanning its inners
            else:
                # Same strategy: keep the larger container.
                if o_area <= _bbox_area(ib):
                    continue
                _drop(inner, "contained_in_same_strategy")
    return [k for k in kept if k is not None], dropped


def _row_length_cv(rows: list[list[str]]) -> float:
    widths = [len(r) for r in rows]
    if not widths:
        return 0.0
    mean = sum(widths) / len(widths)
    if mean == 0:
        return 0.0
    variance = sum((w - mean) ** 2 for w in widths) / len(widths)
    return (variance ** 0.5) / mean


def _table_score(
    rows: list[list[str]], non_empty: int, n_cols: int) -> float:
    """
    Weighted table-likeness score in [0, 1].

    Combines numeric content, a text label column, a textual header row and
    column-width consistency. No single component is required, so genuine
    non-financial tables (people, lists) can still qualify.
    """
    if not rows or non_empty <= 0:
        return 0.0

    cells = [c for r in rows for c in r]
    numeric = sum(1 for c in cells if _is_numeric(c))
    numeric_ratio = numeric / non_empty

    # Label column: leftmost column should be mostly non-numeric text while other
    # columns hold values (numeric or short text).
    label_score = 0.0
    if n_cols >= 2:
        left = [r[0] for r in rows if r]
        left_text = sum(1 for c in left if c and not _is_numeric(c))
        left_non_empty = sum(1 for c in left if c)
        if left_non_empty > 0 and left_text / left_non_empty >= 0.5:
            other_has_value = any(
            _is_numeric(c) for r in rows for c in r[1:]
            )
            label_score = 1.0 if other_has_value else 0.5

    # Header row: first row should be mostly non-numeric text.
    header_score = 0.0
    first = rows[0]
    first_non_empty = [c for c in first if c]
    if first_non_empty:
        first_text = sum(1 for c in first_non_empty if not _is_numeric(c))
        if first_text / len(first_non_empty) >= 0.6:
            header_score = 1.0

    # Consistency: lower CV is better.
    cv = _row_length_cv(rows)
    max_cv = float(TABLE_CONFIG["max_row_length_cv"])
    consistency = max(0.0, 1.0 - (cv / max_cv)) if max_cv > 0 else 1.0

    return (
        float(TABLE_CONFIG["numeric_score_weight"]) * numeric_ratio
        + float(TABLE_CONFIG["label_score_weight"]) * label_score
        + float(TABLE_CONFIG["header_score_weight"]) * header_score
        + float(TABLE_CONFIG["consistency_score_weight"]) * consistency
    )


def _config_float(key: str, default: float) -> float:
    """Read a numeric TABLE_CONFIG value, falling back to ``default``."""
    try:
        return float(TABLE_CONFIG.get(key, default))
    except (TypeError, ValueError):
        return default


_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'&().,/%-]*")


def _cell_structure_ratios(
    rows: list[list[str]],
) -> tuple[float, float]:
    """
    Compute ``(tiny_fragment_ratio, coherent_cell_ratio)`` over non-empty
    cells of cleaned rows.

    tiny_fragment_ratio — fraction of cells with at most two alphanumeric
    characters. Justified narrative text reflowed by the "text" strategy
    splits words into 1-3 character shards; genuine table cells are
    complete tokens or values.

    coherent_cell_ratio — fraction of cells that are numeric or complete
    word tokens (``[A-Za-z][A-Za-z'&().,/%-]*``, length >= 3). This measures
    cell *structure*, not numeric density, so legitimate non-financial
    tables of complete words remain supported.

    Both ratios are 0.0 for empty input; callers must guard non-empty.
    """
    cells = [c for row in rows for c in row if c]
    if not cells:
        return 0.0, 0.0
    tiny = sum(
        1 for c in cells if sum(1 for ch in c if ch.isalnum()) <= 2
    )
    coherent = sum(
        1
        for c in cells
        if _is_numeric(c)
        or (len(c) >= 3 and _WORD_TOKEN_RE.fullmatch(c) is not None)
    )
    n = len(cells)
    return tiny / n, coherent / n


# ---------------------------------------------------------------------------
# Reference-list detection (glossary / index-navigation)
# ---------------------------------------------------------------------------

_PAGE_NUM_RE = re.compile(r"^[\d][\d,;\s]*$")
_SECTION_REF_RE = re.compile(
    r"(?i)(brsr|\bbg?ri\b|\bmd&?a\b|unpri|\bepfi\b|equator|cdp|tcfd|sasb|hst\b)"
)
_NAV_GLYPH_RE = re.compile(r"[▸►➤•·]")
# Acronym-shaped tokens must contain at least one letter: pure digit runs
# (1008, 2024, year fragments inside (cid:NNNN) artifacts) are not
# acronyms and must not count toward index-grid repetition.
_ACRONYM_TOKEN_RE = re.compile(r"(?=[A-Z0-9&]*[A-Z])[A-Z0-9&]{2,8}")
# Fiscal/bare years: FY2023, FY 2023, FY-2023, 2023, FY2024-25, 2024-25.
# The FY-prefixed alternative cannot use a leading \b before the digits
# (FY and 2023 are one word), so it is matched as its own branch.
_FY_YEAR_RE = re.compile(
    r"(?i)\bfy\s*[-–]?\s*(?:19|20)\d{2}"
    r"|\b(?:19|20)\d{2}\b(?:\s*[-–/]\s*\d{2,4})?"
)


def _is_abbrev_like(cell: str) -> bool:
    """Short label-ish cell: <=20 chars, <=3 spaces, contains a letter."""
    if not cell or len(cell) > 20 or cell.count(" ") > 3:
        return False
    return any(ch.isalpha() for ch in cell)


def _median_len(cells: list) -> float:
    if not cells:
        return 0.0
    vals = sorted(len(c) for c in cells)
    n = len(vals)
    mid = n // 2
    return float(vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2)


def _looks_like_glossary(rows: list) -> bool:
    """
    Two-column abbreviation -> definition lists (e.g. 'ADM AI' ->
    'Application Development and Maintenance Artificial Intelligence').

    All signals required:
      * exactly two columns, >=3 rows, >=60% of rows a filled pair;
      * >=60% of first-column cells are short abbreviation-like labels;
      * second-column cells are markedly longer than first-column cells;
      * almost no numeric cells and no year-like tokens — i.e. no
        financial period/value structure.
    """
    cleaned = _clean_rows(rows)
    if len(cleaned) < 3:
        return False
    if max(len(r) for r in cleaned) != 2:
        return False
    padded = _pad_rows(cleaned)
    pairs = [r for r in padded if r[0] and r[1]]
    if len(pairs) < 3 or len(pairs) / len(cleaned) < 0.6:
        return False
    left = [r[0] for r in pairs]
    right = [r[1] for r in pairs]
    if sum(1 for c in left if _is_abbrev_like(c)) / len(left) < 0.6:
        return False
    med_l = _median_len(left)
    med_r = _median_len(right)
    if med_r < 15 and med_r < med_l + 4:
        return False
    cells = [c for r in cleaned for c in r if c]
    if not cells:
        return False
    numeric = sum(1 for c in cells if _is_numeric(c)) / len(cells)
    has_year = any(_FY_YEAR_RE.search(c) for c in cells)
    return numeric <= 0.15 and not has_year


def _is_ref_like_cell(cell: str) -> bool:
    """
    Navigation/reference cell: arrow/bullet glyph, known section acronym,
    or a ``(cid:NNN)`` artifact that is NOT embedded in a mostly-numeric
    cell. ``cid:`` glyphs also appear inside legitimate numbers due to
    the document's font encoding, so digit-dominated cells do not count.
    """
    if _NAV_GLYPH_RE.search(cell) or _SECTION_REF_RE.search(cell):
        return True
    if "cid:" not in cell:
        return False
    digits = sum(ch.isdigit() for ch in cell)
    return digits / max(1, len(cell)) < 0.5


def _looks_like_index_grid(rows: list) -> bool:
    """
    Index / navigation grids: page-number reference columns paired with
    repeated section labels or navigation markers (BRSR/GRI cross-refs).

    Signal A — some column is >=60% bare page-number-like cells AND the
    remaining cells show a strong index signature: an ALL-CAPS/digit
    acronym token repeated >=3 times, a navigation marker (``cid:`` glyph
    or arrow/bullet), or a section acronym repeated >=2 times. Repetition
    counts only acronym-shaped tokens, so ordinary labels like
    'Total Revenue' or 'FY2023' cannot trigger it.

    Signal B — >=40% of all non-empty cells are navigation glyphs,
    ``cid:`` artifacts or known section-reference acronyms.
    """
    cleaned = _clean_rows(rows)
    if len(cleaned) < 2:
        return False
    width = max(len(r) for r in cleaned)
    if width < 2:
        return False
    padded = _pad_rows(cleaned)
    all_cells = [c for r in padded for c in r if c]

    for col in range(width):
        cells = [r[col] for r in padded if r[col]]
        if len(cells) < 2:
            continue
        page_ratio = (
            sum(1 for c in cells if _PAGE_NUM_RE.match(c)) / len(cells)
        )
        if page_ratio < 0.6:
            continue
        others = [
            c
            for r in padded
            for j, c in enumerate(r)
            if j != col and c
        ]
        if not others:
            continue
        counts: dict = {}
        for c in others:
            for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9&]{1,}", c):
                if _ACRONYM_TOKEN_RE.fullmatch(tok):
                    counts[tok] = counts.get(tok, 0) + 1
        top = max(counts.values()) if counts else 0
        # "cid:" is deliberately NOT a marker here: this document's font
        # encoding emits (cid:NNNN) artifacts inside legitimate numbers,
        # which would falsely mark financial tables as navigation grids.
        # Index grids are still caught by acronym repetition, section
        # acronyms, and arrow/bullet glyphs.
        has_marker = any(_NAV_GLYPH_RE.search(c) for c in others)
        has_section = any(_SECTION_REF_RE.search(c) for c in others)
        if top >= 3 or has_marker or (has_section and top >= 2):
            return True

    if all_cells:
        ref_like = sum(1 for c in all_cells if _is_ref_like_cell(c))
        if ref_like / len(all_cells) >= 0.4:
            return True
    return False


def _serialize_definition_list(rows: list) -> str:
    """
    Serialise a two-column abbreviation/definition structure as simple
    ``term -> definition`` lines. No ``Columns:`` header and no
    label/value financial semantics are invented.
    """
    lines: list[str] = []
    for r in _pad_rows(_clean_rows(rows)):
        term = " ".join(r[0].split())
        definition = " ".join(
            " ".join(c.split()) for c in r[1:] if c
        ).strip()
        if term and definition:
            lines.append(f"{term} -> {definition}")
        elif term or definition:
            lines.append(term or definition)
    return "\n".join(lines)


def _validate_table_candidate(
    rows: list, bbox, page_bbox, strategy: Optional[str] = None
) -> tuple[bool, Optional[str]]:
    """
    Decide whether a detected candidate is a genuine table.

    Returns
    -------
    (accepted, reason)
        reason is None when accepted, otherwise a short machine-readable
        string describing why the candidate was rejected.
    """
    cleaned = _clean_rows(rows)
    if not cleaned:
        return False, "empty"

    n_rows = len(cleaned)
    widths = [len(r) for r in cleaned]
    n_cols = max(widths)
    total_cells = sum(widths)
    non_empty = sum(1 for r in cleaned for c in r if c)

    if n_rows < int(TABLE_CONFIG["min_rows"]):
        return False, "too_few_rows"
    if n_cols < int(TABLE_CONFIG["min_cols"]):
        return False, "too_few_cols"
    if total_cells < int(TABLE_CONFIG["min_cells"]):
        return False, "too_few_cells"
    if non_empty / total_cells < float(TABLE_CONFIG["min_cell_fill"]):
        return False, "low_fill"
    if _row_length_cv(cleaned) > float(TABLE_CONFIG["max_row_length_cv"]):
        return False, "inconsistent_rows"

    # Reject glossary-like Term / Definition layouts where most cells hold long
    # prose. This is a structural signal, not a numeric one, so short-value
    # text tables (people, lists) are unaffected.
    prose_max_len = int(TABLE_CONFIG["prose_cell_max_len"])
    max_prose_ratio = float(TABLE_CONFIG["max_prose_cell_ratio"])
    prose_cells = sum(
        1 for r in cleaned for c in r if c and len(c) > prose_max_len
    )
    if non_empty > 0 and prose_cells / non_empty > max_prose_ratio:
        return False, "prose_heavy"

    # Index / navigation grids (BRSR-style page cross-references) are
    # reference lists, not tables — reject so their text stays in prose.
    if _looks_like_index_grid(cleaned):
        return False, "index_navigation"

    # Text-strategy (borderless) candidates have no geometric anchor, so
    # narrative pages can be reflowed into pseudo-table grids. Apply
    # stricter structural gates to them only; "lines" and legacy
    # (strategy=None) candidates keep the generic behaviour.
    if strategy == "text":
        frag_ratio, coherent_ratio = _cell_structure_ratios(cleaned)
        if frag_ratio > _config_float("max_tiny_fragment_ratio", 0.30):
            return False, "fragmented_prose"
        if coherent_ratio < _config_float("min_coherent_cell_ratio", 0.50):
            return False, "incoherent_cells"
        # Cover / title layouts: tiny sparse grids of display text carry no
        # numeric content at all — they are not tables. Requires ALL of:
        # <6 rows, zero numeric cells, fill <0.75. Text strategy only.
        numeric_cells = sum(
            1 for r in cleaned for c in r if _is_numeric(c)
        )
        if (
            n_rows < 6
            and numeric_cells == 0
            and non_empty / total_cells < 0.75
        ):
            return False, "cover_layout"

    if page_bbox and bbox:
        try:
            page_area = _bbox_area(tuple(page_bbox))
            table_area = _bbox_area(tuple(bbox))
            if strategy == "text":
                max_coverage = _config_float(
                    "text_max_page_coverage", 0.50
                )
                coverage_reason = "text_page_frame"
            else:
                max_coverage = float(TABLE_CONFIG["max_page_coverage"])
                coverage_reason = "page_frame"
            if page_area > 0 and table_area / page_area > max_coverage:
                return False, coverage_reason
        except Exception:
            pass

    score = _table_score(cleaned, non_empty, n_cols)
    min_score = (
        _config_float("text_min_table_score", 0.40)
        if strategy == "text"
        else float(TABLE_CONFIG["min_table_score"])
    )
    if score < min_score:
        return False, f"low_score:{score:.2f}"

    return True, None


def _is_year_like(cell: str) -> bool:
    """True for a bare 4-digit year such as ``2023`` (``FY2023`` is already non-numeric)."""
    text = cell.strip()
    return len(text) == 4 and text.isdigit() and 1900 <= int(text) <= 2099


def _looks_like_header_row(row: list[str]) -> bool:
    """
    A row is header-like when it has at least two non-empty cells and they are
    mostly non-numeric text.

    The two-cell minimum prevents single-cell section labels (e.g. "ASSETS")
    from being consumed as a header row; they are preserved as table content.

    A row carrying any bare non-year number is data, not a header: a ragged
    row such as ``["Revenue", "120", "extra"]`` has two text cells but is a
    data row. Year-like numbers still count as header text so genuine
    year-column headers (``["Item", "2023", "2024"]``) are preserved.
    """
    non_empty = [c for c in row if c]
    if len(non_empty) < 2:
        return False
    if any(_is_numeric(c) and not _is_year_like(c) for c in non_empty):
        return False
    text_cells = sum(
        1 for c in non_empty if not _is_numeric(c) or _is_year_like(c)
    )
    return text_cells / len(non_empty) >= 0.6


_MAX_HEADER_ROWS = 2


def _split_header_rows(
    rows: list[list[str]],
) -> tuple[list[list[str]], list[list[str]], list[int]]:
    """
    Separate leading header-like rows from the data rows.

    A header row is one whose cells are mostly non-numeric text and that has
    at least two non-empty cells. The split stops at the first row that looks
    like data, or after ``_MAX_HEADER_ROWS`` header rows (real financial table
    headers are at most two rows deep), which prevents a text-dominant table
    from having all of its data consumed as a header.

    This handles multi-row financial headers such as ``FY2023`` /
    ``Standalone Consolidated`` while keeping single-cell section labels as
    table content.

    Leading sparse rows (fewer than two non-empty cells, e.g. a single-cell
    section label like ``ASSETS``) are skipped as header candidates and
    retained as data; a genuine header-like row after them is still found.
    A lone period or scope token (``FY2023``, ``Standalone``) is a
    recognised header token, not a section label, and is never skipped.

    Returns ``(header_rows, data_rows, header_positions)`` where
    ``header_positions`` gives each header row's index in ``rows`` so callers
    can align auxiliary per-row data (e.g. the occupancy grid).
    """
    n = len(rows)
    start = 0
    while start < n:
        non_empty = [c for c in rows[start] if c]
        if len(non_empty) >= 2:
            break
        # Exactly one non-empty cell: skip it as a section label only when
        # it is not a recognised period/scope header token.
        if non_empty and _header_cell_kind(non_empty[0]) != "other":
            break
        start += 1
    if start >= n:
        # Every row is sparse; keep the original first-row fallback.
        start = 0

    header_rows: list[list[str]] = []
    header_pos: list[int] = []
    i = start
    while (
        i < n
        and len(header_rows) < _MAX_HEADER_ROWS
        and _looks_like_header_row(rows[i])
    ):
        header_rows.append(rows[i])
        header_pos.append(i)
        i += 1

    if not header_rows:
        # No header row detected. When leading sparse labels were skipped
        # and the first remaining row is obviously numeric data, do not
        # promote it to a header — return everything as data so no column
        # keys are invented and the label/content rows are preserved.
        if start > 0 and any(
            _is_numeric(c) and not _is_year_like(c)
            for c in rows[start]
            if c
        ):
            return [], list(rows), []
        # Otherwise fall back to treating the first non-skipped row as the
        # header so values still get column keys, while sparse leading
        # labels remain data.
        return [rows[start]], rows[:start] + rows[start + 1:], [start]

    # Data rows preserve original order: skipped leading labels first,
    # then everything after the header block.
    return header_rows, rows[:start] + rows[i:], header_pos


_SCOPE_LABELS = {"standalone", "consolidated"}


def _is_period_token(token: str) -> bool:
    """True for period tokens like ``2023``, ``FY2023``, ``2023-24``, ``FY2023/24``."""
    t = token.strip().upper()
    if t.startswith("FY"):
        t = t[2:]
    if not re.fullmatch(r"\d{4}([-/]\d{2,4})?", t):
        return False
    return 1900 <= int(t[:4]) <= 2099


def _header_cell_kind(text: str) -> str:
    """
    Classify a header cell as ``'period'``, ``'scope'``, or ``'other'`` for
    canonical ordering. Only exact scope labels and cells whose every token
    is a period token are recognised; anything else is ``'other'`` and keeps
    row order untouched.
    """
    stripped = text.strip()
    if not stripped:
        return "other"
    if stripped.lower() in _SCOPE_LABELS:
        return "scope"
    tokens = stripped.split()
    if tokens and all(_is_period_token(t) for t in tokens):
        return "period"
    return "other"


def _merge_headers(
    header_rows: list[list[str]], header_srcs: Optional[list[list[int]]] = None
) -> list[str]:
    """
    Build one header string per column from a multi-row header block.

    Each header row is fill-forwarded independently: a blank cell inherits the
    previous non-empty cell in that row, which reconstructs merged cells such as
    a period or scope spanning several columns. The per-column tokens are then
    joined with a space, so both arrangements below collapse correctly::

        FY2023            FY2024              Standalone        Consolidated
        Standalone  Consolidated  Standalone  Consolidated   FY2023   FY2024

    yielding ``FY2023 Standalone``, ``FY2023 Consolidated``, etc.

    Nothing is invented: interior blanks inherit the previous non-empty cell
    of that same row (the standard representation of a horizontally merged
    cell), while a trailing blank inherits it only when another header row
    holds a genuine token in that column. A column that has no token in any
    header row stays blank rather than receiving a guessed period or scope.

    ``header_srcs`` (optional) is a parallel grid of physical-cell indices
    produced by the occupancy-grid reconstruction. When present, fill-forward
    is disabled entirely — Grid B already propagated every validated merged
    footprint, so an empty slot stays empty and no scope or period is inferred
    from neighbouring cells — and duplicate suppression is provenance-aware:
    a token is skipped only when the SAME physical cell already contributed
    the SAME text to that column (a vertically merged header), while
    identical labels originating from DIFFERENT physical cells are both
    preserved.
    """
    if not header_rows:
        return []
    width = max(len(r) for r in header_rows)
    if header_srcs is not None and len(header_srcs) != len(header_rows):
        # A provenance grid that does not align row-for-row with the header
        # rows must never silently fall back to fill-forward: reconstructed
        # geometry headers would then inherit neighbouring scope/period
        # labels. Callers are expected to discard mismatched provenance and
        # re-run the legacy merge explicitly.
        raise ValueError(
            "header_srcs length does not match header_rows; "
            "refusing to merge headers with mismatched provenance"
        )
    use_srcs = header_srcs is not None

    padded_rows = [list(r) + [""] * (width - len(r)) for r in header_rows]
    # For each column, the set of header rows holding a genuine (non-blank)
    # token. A trailing blank may inherit the carried value only when another
    # row labels the same column — otherwise the blank is ambiguous.
    col_token_rows = [
        {r for r, prow in enumerate(padded_rows) if prow[c]}
        for c in range(width)
    ]

    # Reconstruct horizontally merged cells in every header row by
    # fill-forward. A blank cell inherits the previous non-empty cell of that
    # same row only; values from other rows are never carried sideways.
    filled_rows: list[list[tuple[str, int]]] = []
    for hidx, hrow in enumerate(header_rows):
        padded = padded_rows[hidx]
        if use_srcs:
            srow = list(header_srcs[hidx])
            srow = (srow + [-1] * width)[:width]
            # With a validated occupancy grid, merged footprints were already
            # populated during reconstruction, so cells are emitted verbatim:
            # an empty slot stays empty and no scope or period is inferred
            # from neighbouring cells.
            filled_rows.append(list(zip(padded, srow)))
            continue
        srow = [-1] * width
        # Index of the last non-empty cell: blanks beyond it are "trailing".
        last_nonempty = -1
        for i, v in enumerate(padded):
            if v:
                last_nonempty = i
        carried_text, carried_src = "", -1
        filled: list[tuple[str, int]] = []
        for c_idx, (cell, src) in enumerate(zip(padded, srow)):
            if cell:
                carried_text, carried_src = cell, src
                filled.append((cell, src))
            elif (
                c_idx <= last_nonempty
                or col_token_rows[c_idx] - {hidx}
            ):
                filled.append((carried_text, carried_src))
            else:
                # Trailing blank with no token in any other header row:
                # ambiguous — leave empty rather than inventing a label.
                filled.append(("", -1))
        filled_rows.append(filled)

    merged: list[str] = []
    for col in range(width):
        parts: list[str] = []
        seen: set = set()
        for frow in filled_rows:
            cell, src = frow[col]
            if not cell:
                continue
            key = (cell, src) if use_srcs else cell
            if key in seen:
                continue
            seen.add(key)
            parts.append(cell)
        # Canonical ordering: when a column's tokens are exclusively
        # recognised period and/or scope labels, serialise periods before
        # scopes regardless of which header row they appeared on. Columns
        # containing any other text keep row order untouched.
        if {_header_cell_kind(p) for p in parts} == {"period", "scope"}:
            parts = [
                p for p in parts if _header_cell_kind(p) == "period"
            ] + [p for p in parts if _header_cell_kind(p) == "scope"]
        merged.append(" ".join(parts).strip())
    return merged


# ---------------------------------------------------------------------------
# Merged-cell geometry reconstruction (Grid A / Grid B)
# ---------------------------------------------------------------------------
# Three tolerances are deliberately kept separate:
#   _GEOMETRY_EPS  — float noise guard for the positive-area overlap test ONLY.
#   snap_tolerance — per-candidate detection tolerance; validates that cell
#                    edges lie on grid coordinates.
#   span_tolerance — TABLE_CONFIG["span_tolerance"]; validates that a merged
#                    cell's far edge (x1/bottom) lands on a grid boundary.
_GEOMETRY_EPS = 1e-6


def _near(value: float, coords: list, tolerance: float) -> bool:
    """True when ``value`` is within ``tolerance`` of any coordinate."""
    return any(abs(float(value) - float(c)) <= tolerance for c in coords)


def _is_valid_tolerance(value: float) -> bool:
    """
    A geometric tolerance must be a finite, non-negative number.

    Zero is valid: it degrades matching to exact coordinate equality, which
    the grid logic already supports. NaN and infinities are rejected because
    every comparison against them is False, which would silently reject all
    geometry; negatives are rejected because they invert the intended
    tolerance semantics.
    """
    return math.isfinite(value) and value >= 0


def _build_original_grid(table) -> Optional[dict]:
    """
    Grid A — a read-only replica of pdfplumber's own logical grid.

    pdfplumber groups ``table.rows`` by each cell's exact ``top`` and aligns
    ``Row.cells`` to the sorted set of unique ``x0`` values, so a physical
    bbox's logical position is ``(rank of top, rank of x0)``. This function
    re-derives that mapping and validates it one-to-one against
    ``Row.cells``:

    * every physical bbox must appear at exactly its computed slot;
    * no two physical cells may claim the same slot (duplicate origin);
    * the number of non-None ``Row.cells`` entries must equal
      ``len(table.cells)``.

    Returns a dict of positions/rank maps, or None when the table does not
    expose a consistent logical grid. ``Row.cells`` is never modified.
    """
    cells_raw = getattr(table, "cells", None)
    rows_obj = getattr(table, "rows", None)
    if not cells_raw or rows_obj is None:
        return None
    try:
        cells = [tuple(c) for c in cells_raw]
        rows_obj = list(rows_obj)
    except Exception:
        return None
    if not cells or not rows_obj or any(len(c) != 4 for c in cells):
        return None

    xs = sorted({c[0] for c in cells})
    tops = sorted({c[1] for c in cells})
    if len(rows_obj) != len(tops):
        return None
    top_rank = {t: i for i, t in enumerate(tops)}
    x_rank = {x: i for i, x in enumerate(xs)}

    claimed: set = set()
    for bbox in cells:
        r = top_rank.get(bbox[1])
        c = x_rank.get(bbox[0])
        if r is None or c is None:
            return None
        row_cells = getattr(rows_obj[r], "cells", None)
        if row_cells is None or c >= len(row_cells):
            return None
        slot = row_cells[c]
        if slot is None or tuple(slot) != bbox:
            return None
        if (r, c) in claimed:
            return None
        claimed.add((r, c))

    non_none = 0
    for row in rows_obj:
        for cell in getattr(row, "cells", None) or []:
            if cell is not None:
                non_none += 1
    if non_none != len(cells):
        return None

    return {
        "cells": cells,
        "rows": rows_obj,
        "xs": xs,
        "tops": tops,
        "top_rank": top_rank,
        "x_rank": x_rank,
        "n_rows": len(rows_obj),
        "n_cols": len(xs),
    }


def _build_occupancy_grid(
    table,
    extracted_rows: list,
    snap_tolerance,
    span_tolerance,
) -> Optional[dict]:
    """
    Grid B — reconstructed occupancy, built only after Grid A validates.

    For every physical bbox this computes its logical footprint: the origin
    (rank of ``top`` / ``x0``) plus the span extent found by matching the
    far edges (``x1`` / ``bottom``) against the grid boundaries within
    ``span_tolerance``. Exactly one matching extent is required per axis —
    zero or ambiguous matches reject the whole grid.

    ``text`` holds, for every covered slot, the text found at the physical
    cell's ORIGINAL ``(r, c)`` position in ``extracted_rows`` (the single
    ``table.extract()`` output — never re-extracted). ``cell_index`` holds
    the index of the covering physical cell, or -1 for uncovered slots.

    Returns None on any inconsistency; callers must fall back to the plain
    text-only header merge. Missing ``snap_tolerance`` also returns None —
    no tolerance is ever assumed.
    """
    if snap_tolerance is None or span_tolerance is None:
        return None
    orig = _build_original_grid(table)
    if orig is None:
        return None

    cells = orig["cells"]
    xs = orig["xs"]
    tops = orig["tops"]
    n_rows = orig["n_rows"]
    n_cols = orig["n_cols"]
    try:
        snap = float(snap_tolerance)
        span = float(span_tolerance)
    except (TypeError, ValueError):
        return None
    if not (_is_valid_tolerance(snap) and _is_valid_tolerance(span)):
        return None

    # Column/row boundaries are defined by pdfplumber's own logical
    # coordinates — a single sorted sequence each, so there is no
    # index-alignment assumption between independently clustered edge lists.
    table_right = max(c[2] for c in cells)
    table_bottom = max(c[3] for c in cells)

    def col_right(j: int) -> float:
        return xs[j + 1] if j + 1 < n_cols else table_right

    def row_bottom(i: int) -> float:
        return tops[i + 1] if i + 1 < n_rows else table_bottom

    # Near-edge validation: origins must lie on grid coordinates.
    for x0, top, x1, bottom in cells:
        if not (_near(x0, xs, snap) and _near(top, tops, snap)):
            return None
        if not (x1 > x0 and bottom > top):
            return None

    def slot_text(r: int, c: int):
        try:
            return extracted_rows[r][c]
        except (IndexError, TypeError):
            return None

    text_grid = [[None] * n_cols for _ in range(n_rows)]
    index_grid = [[-1] * n_cols for _ in range(n_rows)]
    claimed: set = set()

    for idx, (x0, top, x1, bottom) in enumerate(cells):
        r = orig["top_rank"][top]
        c = orig["x_rank"][x0]

        col_hits = [
            k for k in range(n_cols - c)
            if abs(x1 - col_right(c + k)) <= span
        ]
        row_hits = [
            k for k in range(n_rows - r)
            if abs(bottom - row_bottom(r + k)) <= span
        ]
        if len(col_hits) != 1 or len(row_hits) != 1:
            return None  # far edge off-grid or ambiguous span
        kc, kr = col_hits[0], row_hits[0]

        origin_text = slot_text(r, c)
        for rr in range(r, r + kr + 1):
            for cc in range(c, c + kc + 1):
                if (rr, cc) in claimed:
                    return None  # conflicting footprint claim
                claimed.add((rr, cc))
                text_grid[rr][cc] = origin_text
                index_grid[rr][cc] = idx

    # Positive-area physical overlap invalidates the grid. EPS is used ONLY
    # here — never as a geometric tolerance.
    for i in range(len(cells)):
        ax0, atop, ax1, abot = cells[i]
        for j in range(i + 1, len(cells)):
            bx0, btop, bx1, bbot = cells[j]
            if (
                min(ax1, bx1) - max(ax0, bx0) > _GEOMETRY_EPS
                and min(abot, bbot) - max(atop, btop) > _GEOMETRY_EPS
            ):
                return None

    return {
        "text": text_grid,
        "cell_index": index_grid,
        "n_rows": n_rows,
        "n_cols": n_cols,
    }


def _reconstruct_header_rows(
    rows: list, grid: dict, raw_indices: list[int], width: int
) -> tuple[list[list[str]], list[list[int]]]:
    """
    Rebuild the header rows using the occupancy grid.

    ``raw_indices`` are the indices (into the raw ``table.extract()`` output)
    of the rows that form the header block. For every slot covered by a
    validated physical cell, the text written is the text at that cell's
    ORIGINAL ``(r, c)`` position — so a merged header value is propagated
    into covered slots without re-extraction, and slots no cell reaches stay
    empty (no guessing). Returns the reconstructed rows plus a parallel
    grid of physical-cell indices for provenance-aware dedup.
    """
    text_g = grid["text"]
    index_g = grid["cell_index"]
    n_cols = grid["n_cols"]
    out_rows: list[list[str]] = []
    out_srcs: list[list[int]] = []
    for raw_idx in raw_indices:
        orig_row = rows[raw_idx] if raw_idx < len(rows) else []
        t_row: list = []
        s_row: list[int] = []
        for c in range(width):
            if (
                0 <= raw_idx < grid["n_rows"]
                and c < n_cols
                and index_g[raw_idx][c] >= 0
            ):
                val = text_g[raw_idx][c]
                if val is None and c < len(orig_row):
                    val = orig_row[c]
                t_row.append(val)
                s_row.append(index_g[raw_idx][c])
            else:
                t_row.append(orig_row[c] if c < len(orig_row) else None)
                s_row.append(-1)
        norm = ["" if v is None else str(v).strip() for v in t_row]
        out_rows.append(norm + [""] * max(0, width - len(norm)))
        out_srcs.append(s_row + [-1] * max(0, width - len(s_row)))
    return out_rows, out_srcs


def _detect_label_column(
    headers: list[str], data_rows: list[list[str]]
) -> Optional[int]:
    """
    Pick the column that holds row labels.

    The leftmost column is preferred when it is text-dominant and the other
    columns hold values. Returns None when no clear label column exists.
    """
    if not data_rows or len(data_rows[0]) < 2:
        return None
    left = [r[0] for r in data_rows if r and r[0]]
    if not left:
        return None
    text_left = sum(1 for c in left if not _is_numeric(c))
    if text_left / len(left) >= 0.5:
        return 0
    return None


def serialize_table(
    rows: list[list[Optional[str]]], occupancy_grid: Optional[dict] = None
) -> str:
    """
    Serialise a detected table into readable, self-contained text.

    Leading header-like rows are merged into one header per column (with
    merged-cell carry-forward), so reporting periods and
    Standalone/Consolidated scopes stay attached to their values::

        Columns: FY2023 Standalone | FY2023 Consolidated
        Total revenue -> FY2023 Standalone: 1,200 | FY2023 Consolidated: 3,400

    Empty cells are omitted. Nothing is ever invented: a missing header
    or value simply does not appear in the output.

    Parameters
    ----------
    rows : list[list[str or None]]
        A table as returned by pdfplumber's ``Table.extract()``.
    occupancy_grid : dict, optional
        A validated Grid B produced by ``_build_occupancy_grid``. When
        present, only the header-block rows are reconstructed from physical
        cell footprints; data rows keep the raw ``extract()`` output. When
        None (missing tolerance or invalid geometry), the conservative
        text-only fill-forward merge is used unchanged.

    Returns
    -------
    str
        Structured text, or "" when the table has no usable content.
    """
    if not rows:
        return ""

    cleaned, kept = _clean_rows_with_index(rows)
    if not cleaned:
        return ""
    cleaned = _pad_rows(cleaned)
    width = max(len(r) for r in cleaned)

    # _split_header_rows never returns an empty header_rows list: when no header row
    # is detected it falls back to using the first row as the header, so callers
    # always get column keys.
    header_rows, data_rows, header_pos = _split_header_rows(cleaned)

    header_srcs: Optional[list[list[int]]] = None
    if occupancy_grid is not None:
        # Map each header row's cleaned index back to its raw extract() row
        # index via ``kept`` (header positions need not be a prefix when
        # leading section labels were skipped).
        recon_rows, recon_srcs = _reconstruct_header_rows(
            rows, occupancy_grid, [kept[p] for p in header_pos], width
        )
        if len(recon_srcs) == len(header_rows):
            header_rows = recon_rows
            header_srcs = recon_srcs
        else:
            # Defensive: mismatched provenance must not reach _merge_headers
            # (which would raise). Discard the reconstruction entirely and
            # keep the legacy cleaned header rows instead.
            logger.warning(
                "Occupancy-grid header reconstruction produced mismatched "
                "provenance; using legacy header merge."
            )

    headers = _merge_headers(header_rows, header_srcs)
    label_col = _detect_label_column(headers, data_rows)

    lines: list[str] = []
    header_cells = [h for h in headers if h]
    if header_cells:
        lines.append("Columns: " + " | ".join(header_cells))

    for row in data_rows:
        label = ""
        if label_col is not None and label_col < len(row) and row[label_col]:
            label = row[label_col]
        pairs: list[str] = []
        for col, value in enumerate(row):
            if col == label_col:
                continue
            if not value:
                continue
            key = headers[col] if col < len(headers) else ""
            pairs.append(f"{key}: {value}" if key else value)
        if label and pairs:
            lines.append(f"{label} -> " + " | ".join(pairs))
        elif label:
            lines.append(label)
        elif pairs:
            lines.append(" | ".join(pairs))

    return "\n".join(lines)


def _open_plumber(path: str):
    """Open a PDF with pdfplumber, returning None when unavailable or failing."""
    if not _PDFPLUMBER_AVAILABLE:
        return None
    try:
        return pdfplumber.open(path)
    except Exception as exc:
        logger.warning(
            "pdfplumber could not open '%s' for table extraction: %s",
            Path(path).name,
            exc,
        )
        return None


def _text_excluding_boxes(plumber_page, boxes: list) -> str:
    """Extract the page text that lies outside the given table boxes."""
    if not boxes:
        try:
            return (plumber_page.extract_text() or "").strip()
        except Exception as exc:
            logger.warning("Could not read page text: %s", exc)
            return ""

    def _keep(obj) -> bool:
        try:
            ox0 = obj["x0"]
            otop = obj["top"]
            ox1 = obj["x1"]
            obottom = obj["bottom"]
        except (KeyError, TypeError):
            return True
        for (x0, top, x1, bottom) in boxes:
            overlaps = not (
                ox1 < x0 or ox0 > x1 or obottom < top or otop > bottom
            )
            if overlaps:
                return False
        return True

    try:
        filtered = plumber_page.filter(_keep)
        return (filtered.extract_text() or "").strip()
    except Exception as exc:
        # If the filter path fails we must not silently drop the page prose. Falling
        # back to the full page text means serialised table content may also
        # appear once in the prose again, but that is preferable to losing the
        # surrounding narrative (notes, footnotes, commentary) entirely.
        logger.warning(
            "Could not exclude table regions from page text; falling back "
            "to full page text (table content may be duplicated but prose "
            "is preserved): %s",
            exc,
        )
        try:
            return (plumber_page.extract_text() or "").strip()
        except Exception:
            return ""


def _tables_for_page(
    plumber, page_index: int, fallback_text: str
) -> tuple[list[str], str]:
    """
    Build the serialised table blocks and the non-table text for one page.

    Pipeline: content crop -> dual detection passes -> IoU de-duplication ->
    per-candidate validation -> serialise accepted -> exclude *only* accepted
    bboxes from prose. Rejected candidates leave their prose untouched so no
    original text is lost.

    Returns
    -------
    (blocks, base_text)
        blocks    — serialised tables (possibly empty).
        base_text — the text that is NOT part of any accepted table. It
                    equals ``fallback_text`` (the plain pypdf text) when no
                    accepted table is found, so pages without tables are unchanged.
    """
    if plumber is None:
        return [], fallback_text

    try:
        plumber_page = plumber.pages[page_index]
    except Exception as exc:
        logger.warning(
            "pdfplumber could not access page %d: %s", page_index + 1, exc
        )
        return [], fallback_text

    candidates = _dedupe_tables(_candidate_tables(plumber_page))
    if not candidates:
        return [], fallback_text

    page_bbox = (
        0.0,
        0.0,
        float(getattr(plumber_page, "width", 0.0) or 0.0),
        float(getattr(plumber_page, "height", 0.0) or 0.0),
    )

    # Pass 1: extract and validate every candidate. extract() is called
    # exactly once per candidate here; the rows are reused for geometry and
    # serialisation below.
    validated: list[tuple] = []
    for candidate in candidates:
        table, snap_tolerance, strategy = _candidate_parts(candidate)
        try:
            rows = table.extract()
        except Exception as exc:
            logger.warning(
                "Could not extract a table on page %d: %s",
                page_index + 1, exc
            )
            continue

        bbox = getattr(table, "bbox", None)
        accepted, reason = _validate_table_candidate(
            rows, bbox, page_bbox, strategy=strategy
        )
        if not accepted:
            logger.info(
                "Rejected table candidate on page %d (reason=%s): %s",
                page_index + 1,
                reason,
                bbox,
            )
            # Rejected candidates keep their text in the page prose.
            continue
        validated.append((table, strategy, bbox, rows, snap_tolerance))

    # Pass 2: containment pruning runs only over ACCEPTED candidates, so a
    # rejected false positive can never suppress a genuine table.
    validated, _dropped = _prune_contained_candidates(validated)

    # span_tolerance is validated once per page; when missing or malformed,
    # geometry reconstruction is disabled for every candidate (occupancy
    # stays None) rather than guessing a tolerance.
    try:
        span_tolerance = float(TABLE_CONFIG.get("span_tolerance"))
        if not _is_valid_tolerance(span_tolerance):
            span_tolerance = None
    except (TypeError, ValueError):
        span_tolerance = None

    blocks: list[str] = []
    accepted_boxes: list = []
    for table, _strategy, bbox, rows, snap_tolerance in validated:
        # Glossary/reference lists bypass table geometry and serialization:
        # emit simple 'term -> definition' pairs instead of inventing
        # Columns: headers or label/value financial semantics.
        if _looks_like_glossary(rows):
            block = _serialize_definition_list(rows)
        else:
            # Grid B is built from the SAME extract() output — geometry
            # never re-extracts. Invalid geometry, missing or malformed
            # tolerance yields None and serialize_table falls back to the
            # text-only merge. A geometry failure is isolated to this
            # candidate: it must not discard earlier blocks or skip later
            # ones.
            try:
                occupancy = _build_occupancy_grid(
                    table, rows, snap_tolerance, span_tolerance
                )
            except Exception as exc:
                logger.warning(
                    "Geometry reconstruction failed for a table on page %d; "
                    "using text-only header merge: %s",
                    page_index + 1,
                    exc,
                )
                occupancy = None
            block = serialize_table(rows, occupancy_grid=occupancy)
        if not block:
            continue
        blocks.append(block)
        if bbox:
            accepted_boxes.append(tuple(bbox))

    if not blocks:
        return [], fallback_text

    return blocks, _text_excluding_boxes(plumber_page, accepted_boxes)


def extract_pdf_text(file_path: Union[str, Path]) -> list[Document]:
    """
    Extract text from a PDF file and return one Document per page.

    Parameters
    ----------
    file_path : str or Path
        Absolute or relative path to the PDF file.

    Returns
    -------
    list[Document]
        One LangChain Document per page that contains extractable text.
        Each Document has:
            page_content : str   — the page's text (stripped of leading/
                                   trailing whitespace)
            metadata     : dict  — {"source": str, "page": int}
                                   source is the filename only (no directory).
                                   page is 1-indexed.

    Raises
    ------
    FileNotFoundError
        If the path does not point to an existing file.
    ValueError
        If the file is not a PDF, the PDF is encrypted/password-protected,
        the PDF contains no pages, or no page yields any extractable text.
    RuntimeError
        If pypdf raises an unexpected error while reading the file.
    """
    path = Path(file_path).resolve()

    # ------------------------------------------------------------------
    # 1. File existence and extension checks
    # ------------------------------------------------------------------
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise FileNotFoundError(f"Path is not a file: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a .pdf file, got '{path.suffix}' for: {path.name}"
        )

    # ------------------------------------------------------------------
    # 2. Open and read the PDF
    # ------------------------------------------------------------------
    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(
            f"Could not read '{path.name}'. "
            "The file may be corrupt or not a valid PDF."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Unexpected error while opening '{path.name}': {exc}"
        ) from exc

    # ------------------------------------------------------------------
    # 3. Encrypted PDF guard
    # ------------------------------------------------------------------
    if reader.is_encrypted:
        raise ValueError(
            f"'{path.name}' is password-protected. "
            "Please provide a decrypted copy."
        )

    # ------------------------------------------------------------------
    # 4. Empty PDF guard
    # ------------------------------------------------------------------
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"'{path.name}' contains no pages.")

    # ------------------------------------------------------------------
    # 5. Extract text page by page
    # ------------------------------------------------------------------
    filename = path.name   # e.g. "annual_report.pdf" — no directory part
    documents: list[Document] = []
    empty_pages: list[int] = []

    # Optional table extractor. Opening it is best-effort: a missing
    # library or an unreadable file simply leaves ``plumber`` as None and
    # the loop transparently falls back to plain pypdf text.
    plumber = _open_plumber(str(path))
    try:
        for page_index, page in enumerate(reader.pages):
            page_number = page_index + 1  # convert to 1-indexed
            try:
                try:
                    raw_text = page.extract_text()
                except Exception as exc:
                    # A single bad page should not abort the entire document.
                    # Log the problem and record the page as empty so the
                    # caller is informed at the end if all pages failed.
                    logger.warning(
                        "Could not extract text from page %d of '%s': %s",
                        page_number,
                        filename,
                        exc,
                    )
                    raw_text = None

                plain_text = raw_text.strip() if raw_text else ""

                # Detect tables and return their structured text alongside the
                # page text that lies outside any table. When no table is
                # found, ``base_text`` is exactly the plain pypdf text, so
                # pages without tables are byte-for-byte unchanged.
                try:
                    table_blocks, base_text = _tables_for_page(
                        plumber, page_index, plain_text
                    )
                except Exception as exc:
                    # Table extraction is an enhancement, never a hard
                    # requirement: any surprise here degrades to plain text.
                    logger.warning(
                        "Table extraction failed on page %d of '%s': %s",
                        page_number,
                        filename,
                        exc,
                    )
                    table_blocks, base_text = [], plain_text

                # Non-table text first, then each serialised table. Because the
                # table regions were removed from ``base_text``, every figure
                # appears exactly once across the two sources.
                parts = [base_text] + table_blocks
                text = "\n\n".join(part for part in parts if part).strip()

                if not text:
                    logger.warning(
                        "Page %d of '%s' yielded no extractable text "
                        "(may be a scanned image or blank page).",
                        page_number,
                        filename,
                    )
                    empty_pages.append(page_number)
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_number,
                        },
                    )
                )
            finally:
                # Release this page's cached pdfplumber layout data as soon
                # as it is no longer needed. Without this, pdfplumber keeps
                # every page's parsed objects in memory until the whole
                # document is closed, which can exhaust RAM on large PDFs.
                if plumber is not None:
                    try:
                        plumber.pages[page_index].close()
                    except Exception:
                        logger.debug(
                            "Could not release pdfplumber page %d.",
                            page_number,
                            exc_info=True,
                        )
    finally:
        if plumber is not None:
            try:
                plumber.close()
            except Exception:
                logger.debug("Could not close pdfplumber handle.", exc_info=True)

    # ------------------------------------------------------------------
    # 6. Post-extraction validation
    # ------------------------------------------------------------------
    if not documents:
        # Every page was empty or unreadable.
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            f"All {total_pages} page(s) appear to be scanned images, "
            "blank, or otherwise unreadable by pypdf. "
            "Consider using an OCR-based tool for image-only PDFs."
        )

    if empty_pages:
        logger.info(
            "Extracted text from %d of %d page(s) in '%s'. "
            "Pages with no text: %s.",
            len(documents),
            total_pages,
            filename,
            empty_pages,
        )
    else:
        logger.info(
            "Successfully extracted text from all %d page(s) of '%s'.",
            total_pages,
            filename,
        )

    return documents
