"""
diagnose_table_extraction.py
----------------------------
Read-only diagnostic for the table-aware PDF extraction in
``src/pdf_processor.py``.

It runs the real ``extract_pdf_text()`` on two existing annual reports and,
using the optional ``pdfplumber`` dependency, reports which pages contain
detected tables and what each table serialises to. It also runs a few
lightweight heuristics to flag pages where financial information may have
been left unassociated (labels, years, Standalone vs Consolidated, values).

This script only READS the PDFs. It never writes, moves, or re-indexes
anything, never touches the FAISS vector store, and never reads ``.env``.

Usage (run from the project root):

    python scripts/diagnose_table_extraction.py

Nothing is printed beyond bounded summaries and the first part of each
serialised table, so it stays readable for very large reports.
"""

import re
import sys
from pathlib import Path

# --- Make ``src`` importable when run directly ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pdf_processor import (  # noqa: E402
    TABLE_CONFIG,
    _build_occupancy_grid,
    _candidate_parts,
    _candidate_tables,
    _dedupe_tables,
    _is_valid_tolerance,
    _prune_contained_candidates,
    _validate_table_candidate,
    extract_pdf_text,
    serialize_table,
)

# ``pdfplumber`` is optional; import defensively like the source module does.
try:
    import pdfplumber
except ImportError:  # pragma: no cover - only when not installed
    pdfplumber = None

PDFPLUMBER_AVAILABLE = pdfplumber is not None

# --- Configuration --------------------------------------------------------

PDF_FILES = [
    PROJECT_ROOT / "data" / "uploads" / "annual-report-2024-2025.pdf",
    PROJECT_ROOT / "data" / "uploads" / "infosys-foundation-report-2024-25.pdf",
]

# Cap how much of a serialised table is printed, to keep output readable.
MAX_BLOCK_CHARS = 1200

_YEAR_RE = re.compile(r"\b(?:FY\s?)?(?:19|20)\d{2}\b", re.IGNORECASE)
_SCOPE_RE = re.compile(
    r"\b(standalone|consolidated|group|company)\b", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"\d[\d,.]*")


# --- Helpers --------------------------------------------------------------

def _print_rule(char: str = "-", width: int = 72) -> None:
    print(char * width)


def _truncate(text: str, limit: int = MAX_BLOCK_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more chars]"


def _count_numeric_cells(rows: list) -> int:
    """Count data cells (excluding the header row) that hold numbers."""
    count = 0
    for row in rows[1:]:
        for cell in row or []:
            if cell and _NUMBER_RE.search(str(cell)):
                count += 1
    return count


def _assess_associations(rows: list, block: str) -> dict:
    """
    Heuristically check that labels, years, scope and values survived.

    Returns a dict of booleans / counts used for the per-table report.
    """
    labeled_rows = sum(1 for line in block.splitlines() if "->" in line)
    numeric_cells = _count_numeric_cells(rows)
    numbers_in_block = len(_NUMBER_RE.findall(block))
    # A mismatch here means some numeric cell values were dropped/detached.
    dropped_numbers = max(0, numeric_cells - numbers_in_block)

    return {
        "labeled_rows": labeled_rows,
        "has_years": bool(_YEAR_RE.search(block)),
        "has_scope": bool(_SCOPE_RE.search(block)),
        "numeric_cells": numeric_cells,
        "numbers_in_block": numbers_in_block,
        "dropped_numbers": dropped_numbers,
    }


def _format_assessment(assessment: dict) -> str:
    return (
        f"labeled_rows={assessment['labeled_rows']} "
        f"years={'yes' if assessment['has_years'] else 'no'} "
        f"scope={'yes' if assessment['has_scope'] else 'no'} "
        f"numeric_cells={assessment['numeric_cells']} "
        f"numbers_in_text={assessment['numbers_in_block']}"
    )


# --- Per-file analysis ----------------------------------------------------

def analyse_pdf(path: Path, suspicious: list) -> None:
    print()
    _print_rule("=")
    print(f"File: {path.name}")
    print(f"Path: {path}")
    _print_rule("=")

    if not path.is_file():
        print("  !! File not found — skipping.")
        suspicious.append(f"{path.name}: file not found")
        return

    # 1. Run the real extractor. This also proves it never raises on these
    #    documents and shows how many pages yield extractable text.
    try:
        documents = extract_pdf_text(path)
        print(f"Pages with extractable text (extract_pdf_text): {len(documents)}")
    except Exception as exc:  # noqa: BLE001 - diagnostic must not abort
        documents = []
        print(f"  !! extract_pdf_text raised: {type(exc).__name__}: {exc}")
        suspicious.append(f"{path.name}: extract_pdf_text raised {type(exc).__name__}")

    if not PDFPLUMBER_AVAILABLE:
        print("  !! pdfplumber is not installed; table detection skipped.")
        print("     (extract_pdf_text would fall back to plain pypdf text.)")
        return

    # 2. Open independently with pdfplumber for table inspection.
    try:
        pdf = pdfplumber.open(str(path))
    except Exception as exc:  # noqa: BLE001 - diagnostic must not abort
        print(f"  !! pdfplumber could not open the file: {exc}")
        suspicious.append(f"{path.name}: pdfplumber open failed")
        return

    total_pages = len(pdf.pages)
    pages_with_candidates = 0
    accepted_tables = 0
    rejected_candidates = 0
    pruned_candidates = 0
    serialized_tables = 0

    try:
        for page_index, page in enumerate(pdf.pages):
            page_number = page_index + 1

            # Mirror production _tables_for_page: content crop + ruled and
            # borderless passes via _candidate_tables, then IoU dedupe.
            try:
                candidates = _dedupe_tables(_candidate_tables(page))
            except Exception as exc:  # noqa: BLE001
                print(
                    f"  [Page {page_number}] candidate detection failed: {exc}"
                )
                suspicious.append(
                    f"{path.name}: page {page_number} detection failed"
                )
                continue

            if not candidates:
                continue

            pages_with_candidates += 1
            print()
            print(
                f"[Page {page_number}] detected "
                f"{len(candidates)} table candidate(s)"
            )

            # Same per-page span_tolerance validation as production.
            try:
                span_tolerance = float(TABLE_CONFIG.get("span_tolerance"))
                if not _is_valid_tolerance(span_tolerance):
                    span_tolerance = None
            except (TypeError, ValueError):
                span_tolerance = None

            page_bbox = (
                0.0,
                0.0,
                float(getattr(page, "width", 0.0) or 0.0),
                float(getattr(page, "height", 0.0) or 0.0),
            )

            # Pass 1: extract() exactly once per candidate and validate,
            # mirroring production _tables_for_page. Rejected candidates are
            # reported here and never reach containment pruning.
            validated = []  # (table_no, table, strategy, bbox, rows, snap_tol)
            for table_no, candidate in enumerate(candidates, start=1):
                table, snap_tolerance, strategy = _candidate_parts(candidate)

                try:
                    rows = table.extract()
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"  (candidate {table_no}) extraction failed: {exc}"
                    )
                    suspicious.append(
                        f"{path.name}: page {page_number} candidate "
                        f"{table_no} extract() failed"
                    )
                    continue

                bbox = getattr(table, "bbox", None)
                accepted, reason = _validate_table_candidate(
                    rows, bbox, page_bbox, strategy=strategy
                )
                if not accepted:
                    rejected_candidates += 1
                    print(
                        f"  (candidate {table_no}) REJECTED "
                        f"strategy={strategy} (reason={reason})"
                    )
                    continue

                validated.append(
                    (table_no, table, strategy, bbox, rows, snap_tolerance)
                )

            # Pass 2: containment pruning over ACCEPTED candidates only,
            # using the production helper and its
            # (table, strategy, bbox, rows, snap_tolerance) tuple shape.
            prunable = [
                (t, s, b, r, tol)
                for (_n, t, s, b, r, tol) in validated
            ]
            try:
                pruned, dropped = _prune_contained_candidates(prunable)
            except Exception as exc:  # noqa: BLE001
                print(f"  containment pruning failed: {exc}")
                suspicious.append(
                    f"{path.name}: page {page_number} "
                    "containment pruning failed"
                )
                pruned, dropped = prunable, []
            drop_reasons = {id(t): reason for t, reason in dropped}

            # Pass 3: geometry + serialisation for surviving candidates.
            for table_no, table, strategy, bbox, rows, snap_tolerance in (
                validated
            ):
                if id(table) in drop_reasons:
                    pruned_candidates += 1
                    print(
                        f"  (candidate {table_no}) PRUNED "
                        f"strategy={strategy} "
                        f"(reason={drop_reasons[id(table)]})"
                    )
                    continue

                accepted_tables += 1

                # Same geometry path as production: build Grid B from the
                # single extract() output; failure isolates to this
                # candidate and falls back to the text-only merge.
                try:
                    occupancy = _build_occupancy_grid(
                        table, rows, snap_tolerance, span_tolerance
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"  (candidate {table_no}) geometry failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    occupancy = None

                try:
                    block = serialize_table(
                        rows, occupancy_grid=occupancy
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"  (candidate {table_no}) serialisation failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    suspicious.append(
                        f"{path.name}: page {page_number} candidate "
                        f"{table_no} serialise failed"
                    )
                    continue

                if not block:
                    print(
                        f"  (candidate {table_no}) accepted but produced "
                        "no serialised content (empty)."
                    )
                    suspicious.append(
                        f"{path.name}: page {page_number} candidate "
                        f"{table_no} produced no serialised content"
                    )
                    continue

                serialized_tables += 1
                geometry_tag = (
                    "geometry=GridB" if occupancy is not None
                    else "geometry=legacy"
                )
                print(
                    f"  --- accepted table {table_no} "
                    f"[strategy={strategy} {geometry_tag}] ---"
                )
                for line in _truncate(block).splitlines():
                    print(f"    {line}")

                assessment = _assess_associations(rows, block)
                print(f"    [check] {_format_assessment(assessment)}")
                if assessment["dropped_numbers"]:
                    suspicious.append(
                        f"{path.name}: page {page_number} table {table_no} "
                        f"lost {assessment['dropped_numbers']} numeric "
                        "value(s)"
                    )
    finally:
        try:
            pdf.close()
        except Exception:  # noqa: BLE001
            pass

    # 3. Per-file summary.
    print()
    _print_rule("-")
    print(f"Summary for {path.name}")
    print(f"  Total pages in PDF (pdfplumber)      : {total_pages}")
    print(f"  Pages with extractable text          : {len(documents)}")
    print(f"  Pages with table candidates          : {pages_with_candidates}")
    print(f"  Accepted tables                      : {accepted_tables}")
    print(f"  Rejected candidates                  : {rejected_candidates}")
    print(f"  Pruned candidates (containment)     : {pruned_candidates}")
    print(f"  Serialised tables                    : {serialized_tables}")
    if total_pages and pages_with_candidates == 0:
        suspicious.append(
            f"{path.name}: no table candidates on any page "
            "(borderless tables are not detected with default settings)"
        )
    _print_rule("-")


# --- Entry point ----------------------------------------------------------

def main() -> int:
    print()
    _print_rule("=")
    print("Table-aware PDF extraction diagnostic")
    _print_rule("=")
    print(f"Project root     : {PROJECT_ROOT}")
    print(f"pdfplumber ready : {PDFPLUMBER_AVAILABLE}")
    if not PDFPLUMBER_AVAILABLE:
        print("  !! Install pdfplumber to enable table detection.")

    suspicious: list[str] = []
    for path in PDF_FILES:
        analyse_pdf(path, suspicious)

    print()
    _print_rule("=")
    print("Overall report")
    _print_rule("=")
    if suspicious:
        print("Pages / tables that look incomplete or suspicious:")
        for item in suspicious:
            print(f"  - {item}")
    else:
        print("No suspicious pages detected.")
    print()
    print("Done. Nothing was modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
