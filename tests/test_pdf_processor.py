"""Unit tests for src.pdf_processor.extract_pdf_text()."""

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import pdf_processor
from src.pdf_processor import extract_pdf_text, serialize_table


def _escape_pdf_literal(text: str) -> str:
    """Escape backslashes and parentheses for a PDF literal text string."""
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Build a minimal valid PDF 1.4 byte payload with one page per entry."""
    objects: list[bytes] = []

    def add_object(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_object(b"")
    pages_id = add_object(b"")
    font_id = add_object(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )

    page_ids: list[int] = []
    for text in page_texts:
        if text:
            escaped = _escape_pdf_literal(text).encode("latin-1")
            stream = b"BT /F1 12 Tf 72 720 Td (" + escaped + b") Tj ET"
        else:
            stream = b""
        content_body = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        content_id = add_object(content_body)
        page_body = (
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_object(page_body))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    )
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def _write_pdf(path: Path, page_texts: list[str]) -> Path:
    path.write_bytes(_build_pdf_bytes(page_texts))
    return path


def test_extract_valid_multipage_pdf(tmp_path: Path) -> None:
    pdf_path = _write_pdf(
        tmp_path / "financial_summary.pdf",
        ["  Total revenue was USD 120 million.  ", "Net income rose to USD 25 million."],
    )

    docs = extract_pdf_text(pdf_path)

    assert len(docs) == 2
    assert "Total revenue was USD 120 million." in docs[0].page_content
    assert docs[0].page_content == docs[0].page_content.strip()
    assert "Net income rose to USD 25 million." in docs[1].page_content


def test_preserves_filename_only_and_one_indexed_pages(tmp_path: Path) -> None:
    nested_dir = tmp_path / "nested" / "reports"
    nested_dir.mkdir(parents=True)
    pdf_path = _write_pdf(
        nested_dir / "annual_report_2025.PDF",
        ["Page one content.", "Page two content.", "Page three content."],
    )

    docs = extract_pdf_text(str(pdf_path))

    assert [doc.metadata for doc in docs] == [
        {"source": "annual_report_2025.PDF", "page": 1},
        {"source": "annual_report_2025.PDF", "page": 2},
        {"source": "annual_report_2025.PDF", "page": 3},
    ]


def test_skips_blank_page_and_preserves_original_page_numbers(tmp_path: Path) -> None:
    pdf_path = _write_pdf(
        tmp_path / "mixed_pages.pdf",
        ["First page text.", "", "Third page text."],
    )

    docs = extract_pdf_text(pdf_path)

    assert len(docs) == 2
    assert docs[0].metadata == {"source": "mixed_pages.pdf", "page": 1}
    assert docs[1].metadata == {"source": "mixed_pages.pdf", "page": 3}


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        extract_pdf_text(missing_path)


def test_directory_path_raises_file_not_found(tmp_path: Path) -> None:
    folder = tmp_path / "folder.pdf"
    folder.mkdir()

    with pytest.raises(FileNotFoundError, match="not a file"):
        extract_pdf_text(folder)


def test_invalid_extension_raises_value_error(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Expected a \.pdf file"):
        extract_pdf_text(txt_path)


def test_corrupted_pdf_raises_value_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"this is not valid pdf content at all")

    with pytest.raises(ValueError, match="Could not read|corrupt|not a valid PDF"):
        extract_pdf_text(corrupt_path)


def test_zero_page_pdf_raises_value_error(tmp_path: Path) -> None:
    empty_pdf = _write_pdf(tmp_path / "zero_pages.pdf", [])

    with pytest.raises(ValueError):
        extract_pdf_text(empty_pdf)


def test_scanned_or_blank_pdf_raises_value_error(tmp_path: Path) -> None:
    scanned_pdf = _write_pdf(tmp_path / "scanned.pdf", ["", "   "])

    with pytest.raises(ValueError, match="No extractable text found"):
        extract_pdf_text(scanned_pdf)


def test_encrypted_pdf_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "encrypted.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    fake_reader = SimpleNamespace(is_encrypted=True, pages=[])
    monkeypatch.setattr(pdf_processor, "PdfReader", lambda _path: fake_reader)

    with pytest.raises(ValueError, match="password-protected"):
        extract_pdf_text(pdf_path)


def test_unexpected_open_error_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "unreadable.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    def _boom(_path: str) -> None:
        raise OSError("disk read failure")

    monkeypatch.setattr(pdf_processor, "PdfReader", _boom)

    with pytest.raises(RuntimeError, match="Unexpected error while opening"):
        extract_pdf_text(pdf_path)


def test_single_unreadable_page_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "partial_error.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    class _BadPage:
        def extract_text(self) -> str:
            raise RuntimeError("page decode error")

    class _GoodPage:
        def extract_text(self) -> str:
            return "Readable content on page two."

    fake_reader = SimpleNamespace(is_encrypted=False, pages=[_BadPage(), _GoodPage()])
    monkeypatch.setattr(pdf_processor, "PdfReader", lambda _path: fake_reader)

    docs = extract_pdf_text(pdf_path)

    assert len(docs) == 1
    assert docs[0].page_content == "Readable content on page two."
    assert docs[0].metadata == {"source": "partial_error.pdf", "page": 2}


# ---------------------------------------------------------------------------
# Table-aware extraction
# ---------------------------------------------------------------------------
# ``pdfplumber`` is an optional dependency and is not guaranteed to be
# installed in the test environment, so every table test drives the module
# with lightweight fakes that mimic the small slice of the pdfplumber API
# that pdf_processor actually uses (``open``, ``pages``, ``find_tables``,
# ``extract``, ``filter``, ``close``). The tests therefore never depend on
# the real package being present or on any particular PDF layout.

class _TextPage:
    """Minimal pypdf page double that returns fixed text."""

    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakeTable:
    """Mimics ``pdfplumber.table.Table`` for the fields we read."""

    def __init__(self, rows: list, bbox: tuple | None = None) -> None:
        self._rows = rows
        self.bbox = bbox

    def extract(self) -> list:
        return self._rows


class _FakeFilteredPage:
    """Result of ``_FakePlumberPage.filter`` — exposes the non-table text."""

    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakePlumberPage:
    """Minimal pdfplumber page double."""

    def __init__(
        self,
        full_text: str = "",
        non_table_text: str = "",
        tables: list | None = None,
        width: float = 612.0,
        height: float = 792.0,
    ) -> None:
        self._full_text = full_text
        self._non_table_text = non_table_text
        self._tables = tables or []
        self.width = width
        self.height = height

    def within_bbox(self, _bbox) -> "_FakePlumberPage":
        # The real API crops the page; the double returns itself so detection
        # can run on the same tables regardless of the content crop.
        return self

    def find_tables(self, table_settings: dict | None = None) -> list:
        return list(self._tables)

    def extract_text(self) -> str:
        return self._full_text

    def filter(self, _predicate) -> _FakeFilteredPage:
        # The real API removes objects overlapping the given boxes; the
        # double simply yields the pre-computed non-table text.
        return _FakeFilteredPage(self._non_table_text)


class _ExplodingFindPage:
    """Page whose table *detection* fails."""

    def find_tables(self, table_settings: dict | None = None) -> list:
        raise RuntimeError("find_tables failure")

    def extract_text(self) -> str:
        return "fallback text"


class _ExplodingExtractTable:
    """Table whose *extraction* fails."""

    bbox = (0, 0, 10, 10)

    def extract(self) -> list:
        raise RuntimeError("table extract failure")


class _ExplodingExtractPage:
    def __init__(self, tables: list) -> None:
        self._tables = tables

    def find_tables(self, table_settings: dict | None = None) -> list:
        return list(self._tables)

    def extract_text(self) -> str:
        return "fallback text"


class _FakePlumberDocument:
    def __init__(self, pages: list) -> None:
        self.pages = pages
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakePdfPlumberModule:
    """Stands in for the ``pdfplumber`` module."""

    def __init__(self, pages: list, open_error: bool = False) -> None:
        self._pages = pages
        self._open_error = open_error
        self.document: _FakePlumberDocument | None = None

    def open(self, _path: str) -> _FakePlumberDocument:
        if self._open_error:
            raise OSError("cannot open for table extraction")
        self.document = _FakePlumberDocument(self._pages)
        return self.document


def _install_fake_plumber(
    monkeypatch: pytest.MonkeyPatch,
    pages: list,
    open_error: bool = False,
) -> _FakePdfPlumberModule:
    """Force pdf_processor to use the fake pdfplumber module."""
    fake_module = _FakePdfPlumberModule(pages, open_error=open_error)
    monkeypatch.setattr(pdf_processor, "pdfplumber", fake_module)
    monkeypatch.setattr(pdf_processor, "_PDFPLUMBER_AVAILABLE", True)
    return fake_module


# --- serialize_table unit tests -------------------------------------------

def test_serialize_table_preserves_headers_labelled_rows() -> None:
    rows = [
        ["", "Standalone FY2023", "Consolidated FY2023"],
        ["Total revenue", "1,200", "3,400"],
        ["Net income", "250", "600"],
    ]

    result = serialize_table(rows)

    assert "Columns: Standalone FY2023 | Consolidated FY2023" in result
    assert (
        "Total revenue -> Standalone FY2023: 1,200 | "
        "Consolidated FY2023: 3,400" in result
    )
    assert "Net income -> Standalone FY2023: 250 | Consolidated FY2023: 600" in result


def test_serialize_table_keeps_every_year_attached_to_values() -> None:
    rows = [
        ["Metric", "FY2022", "FY2023", "FY2024"],
        ["Revenue", "100", "120", "150"],
        ["Operating cash flow", "30", "42", "55"],
    ]

    result = serialize_table(rows)

    assert "Columns: Metric | FY2022 | FY2023 | FY2024" in result
    assert "Revenue -> FY2022: 100 | FY2023: 120 | FY2024: 150" in result
    assert "Operating cash flow -> FY2022: 30 | FY2023: 42 | FY2024: 55" in result


def test_serialize_table_distinguishes_standalone_and_consolidated() -> None:
    rows = [
        ["", "Standalone", "Consolidated"],
        ["Cash and equivalents", "10", "40"],
    ]

    result = serialize_table(rows)

    assert "Standalone" in result
    assert "Consolidated" in result
    assert "Cash and equivalents -> Standalone: 10 | Consolidated: 40" in result


def test_serialize_table_omits_empty_cells_without_inventing_values() -> None:
    rows = [
        ["Item", "FY2023"],
        ["Revenue", "120"],
        ["Depreciation", None],
    ]

    result = serialize_table(rows)

    # A missing value is simply absent: no placeholder is fabricated.
    assert "Revenue -> FY2023: 120" in result
    assert "Depreciation" in result
    assert "Depreciation ->" not in result
    assert "None" not in result
    assert "nan" not in result.lower()


def test_serialize_table_handles_empty_and_ragged_input() -> None:
    assert serialize_table([]) == ""
    assert serialize_table([[None, None]]) == ""
    assert serialize_table([["", "   "]]) == ""

    ragged = [["Item", "FY2023"], ["Revenue", "120", "extra"]]
    assert "Revenue -> FY2023: 120 | extra" in serialize_table(ragged)


# --- _open_plumber guard ---------------------------------------------------

def test_open_plumber_returns_none_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf_processor, "_PDFPLUMBER_AVAILABLE", False)

    assert pdf_processor._open_plumber("whatever.pdf") is None


# --- end-to-end extraction with tables ------------------------------------

def test_extract_serialises_tables_and_keeps_page_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "annual.pdf", ["placeholder"])

    page = _FakePlumberPage(
        full_text="Total revenue 1,200 3,400",
        non_table_text="All amounts are in USD millions.",
        tables=[
            _FakeTable(
                rows=[
                    ["", "Standalone FY2023", "Consolidated FY2023"],
                    ["Total revenue", "1,200", "3,400"],
                ],
                bbox=(0, 0, 10, 10),
            )
        ],
    )
    fake_module = _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[_TextPage("Total revenue 1,200 3,400")],
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert len(docs) == 1
    assert docs[0].metadata == {"source": "annual.pdf", "page": 1}
    content = docs[0].page_content
    assert "All amounts are in USD millions." in content
    assert "Columns: Standalone FY2023 | Consolidated FY2023" in content
    assert (
        "Total revenue -> Standalone FY2023: 1,200 | "
        "Consolidated FY2023: 3,400" in content
    )
    # The pdfplumber handle is released once extraction finishes.
    assert fake_module.document is not None
    assert fake_module.document.closed is True


def test_extract_avoids_duplicating_table_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "dup.pdf", ["placeholder"])

    page = _FakePlumberPage(
        # What pypdf would flatten the page into (table text included).
        full_text="Total revenue 1,200 3,400\nNotes: all figures in USD millions.",
        # What remains once the table region is removed.
        non_table_text="Notes: all figures in USD millions.",
        tables=[
            _FakeTable(
                rows=[
                    ["Metric", "FY2023"],
                    ["Total revenue", "1,200"],
                ],
                bbox=(0, 0, 10, 10),
            )
        ],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[
                _TextPage(
                    "Total revenue 1,200 3,400\n"
                    "Notes: all figures in USD millions."
                )
            ],
        ),
    )

    docs = extract_pdf_text(pdf_path)
    content = docs[0].page_content

    # Table figures come only from the serialised table, not twice.
    assert content.count("Total revenue") == 1
    assert "Notes: all figures in USD millions." in content
    assert "FY2023: 1,200" in content


def test_extract_page_without_tables_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "no_tables.pdf", ["placeholder"])

    page = _FakePlumberPage(
        full_text="Some narrative.", non_table_text="", tables=[]
    )
    fake_module = _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[_TextPage("  Plain narrative text.  ")],
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert len(docs) == 1
    assert docs[0].page_content == "Plain narrative text."
    assert docs[0].metadata == {"source": "no_tables.pdf", "page": 1}
    assert fake_module.document is not None
    assert fake_module.document.closed is True


def test_extract_mixes_table_and_plain_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "mixed.pdf", ["placeholder", "placeholder"])

    table_page = _FakePlumberPage(
        full_text="Revenue 120",
        non_table_text="Segment overview follows.",
        tables=[
            _FakeTable(
                rows=[["Metric", "FY2023"], ["Revenue", "120"]],
                bbox=(0, 0, 10, 10),
            )
        ],
    )
    plain_page = _FakePlumberPage(full_text="", non_table_text="", tables=[])
    _install_fake_plumber(monkeypatch, [table_page, plain_page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[_TextPage("Revenue 120"), _TextPage("Second page prose.")],
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert [doc.metadata for doc in docs] == [
        {"source": "mixed.pdf", "page": 1},
        {"source": "mixed.pdf", "page": 2},
    ]
    assert "Revenue -> FY2023: 120" in docs[0].page_content
    assert docs[1].page_content == "Second page prose."


# --- graceful failure handling --------------------------------------------

def test_extract_table_detection_error_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "detect_fail.pdf", ["placeholder"])

    _install_fake_plumber(monkeypatch, [_ExplodingFindPage()])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("Page text survives.")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert docs[0].page_content == "Page text survives."
    assert docs[0].metadata == {"source": "detect_fail.pdf", "page": 1}


def test_extract_table_extraction_error_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "extract_fail.pdf", ["placeholder"])

    page = _ExplodingExtractPage(tables=[_ExplodingExtractTable()])
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("Page text survives.")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert docs[0].page_content == "Page text survives."


def test_extract_plumber_open_error_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "open_fail.pdf", ["placeholder"])

    _install_fake_plumber(monkeypatch, [], open_error=True)
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("Plain pypdf text.")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert docs[0].page_content == "Plain pypdf text."
    assert docs[0].metadata == {"source": "open_fail.pdf", "page": 1}


def test_extract_uses_pypdf_when_pdfplumber_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "no_plumber.pdf", ["placeholder"])

    monkeypatch.setattr(pdf_processor, "_PDFPLUMBER_AVAILABLE", False)
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("Only pypdf here.")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert docs[0].page_content == "Only pypdf here."


# ---------------------------------------------------------------------------
# Precision-first table extraction
# ---------------------------------------------------------------------------
# These tests cover the new candidate -> validate gate, multi-row header
# serialisation, IoU de-duplication and the "preserve prose on rejection"
# guarantee. They use the same lightweight pdfplumber doubles as the tests above.


def test_serialize_table_merges_multi_row_headers_with_carry_forward() -> None:
    """A spanned period + scope header block collapses into one key per column."""
    rows = [
        ["", "FY2023", "", "FY2024", ""],
        ["", "Standalone", "Consolidated", "Standalone", "Consolidated"],
        ["Total revenue", "1,200", "3,400", "1,500", "4,000"],
    ]

    result = serialize_table(rows)

    assert "Columns: FY2023 Standalone | FY2023 Consolidated | FY2024 Standalone | FY2024 Consolidated" in result
    assert "Total revenue -> FY2023 Standalone: 1,200 | FY2023 Consolidated: 3,400 | FY2024 Standalone: 1,500 | FY2024 Consolidated: 4,000" in result


def test_serialize_table_preserves_standalone_vs_consolidated_values() -> None:
    rows = [
        ["", "Standalone FY2024", "Consolidated FY2024"],
        ["Cash and equivalents", "10", "40"],
        ["Total assets", "100", "400"],
    ]

    result = serialize_table(rows)

    assert "Standalone FY2024" in result
    assert "Consolidated FY2024" in result
    assert "Cash and equivalents -> Standalone FY2024: 10 | Consolidated FY2024: 40" in result
    assert "Total assets -> Standalone FY2024: 100 | Consolidated FY2024: 400" in result


def test_serialize_table_does_not_invent_missing_context() -> None:
    rows = [
        ["Item", "FY2023", "FY2024"],
        ["Revenue", "120", None],
        ["Depreciation", None, None],
    ]

    result = serialize_table(rows)

    assert "Revenue -> FY2023: 120" in result
    assert "FY2024" not in result.split("Revenue ->", 1)[1].split("\n", 1)[0]
    assert "Depreciation" in result
    assert "Depreciation ->" not in result
    assert "None" not in result
    assert "nan" not in result.lower()


def test_iou_helper_computes_overlap() -> None:
    a = (0, 0, 10, 10)
    b = (5, 0, 15, 10)
    # intersection = 5*10 = 50, union = 100+100-50 = 150
    assert abs(pdf_processor._iou(a, b) - (50.0 / 150.0)) < 1e-9
    assert pdf_processor._iou((0, 0, 1, 1), (100, 100, 101, 101)) == 0.0
    assert pdf_processor._iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_dedupe_tables_merges_overlapping_candidates() -> None:
    t1 = _FakeTable(rows=[["a", "b"], ["1", "2"]], bbox=(0, 0, 10, 10))
    t2 = _FakeTable(rows=[["a", "b"], ["1", "2"]], bbox=(1, 1, 11, 11))  # overlaps t1
    t3 = _FakeTable(rows=[["c", "d"], ["3", "4"]], bbox=(100, 100, 110, 110))

    result = pdf_processor._dedupe_tables([t1, t2, t3])

    assert len(result) == 2


def test_validate_rejects_single_column_narrative() -> None:
    narrative = [
        ["The company delivered strong results in the period under review."],
        ["Revenues grew year on year across all segments."],
        ["Management is pleased with the operational performance."],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        narrative, bbox=(0, 0, 500, 700), page_bbox=(0, 0, 612, 792)
    )

    assert accepted is False
    assert reason == "too_few_cols"


def test_validate_rejects_page_frame_candidate() -> None:
    # A candidate that covers nearly the whole page is a decorative frame, not a table.
    rows = [["a", "b"], ["1", "2"], ["3", "4"]]
    accepted, reason = pdf_processor._validate_table_candidate(
        rows, bbox=(0, 0, 610, 790), page_bbox=(0, 0, 612, 792)
    )

    assert accepted is False
    assert reason == "page_frame"


def test_validate_accepts_non_financial_table() -> None:
    # A people / list table with no numbers should still be accepted via the
    # label-column / header / consistency signals.
    rows = [
        ["Name", "Role", "Tenure"],
        ["Alice Smith", "Director", "5 years"],
        ["Bob Jones", "Manager", "3 years"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows, bbox=(0, 0, 300, 100), page_bbox=(0, 0, 612, 792)
    )

    assert accepted is True
    assert reason is None


def test_validate_accepts_financial_table() -> None:
    rows = [
        ["", "FY2023", "FY2024"],
        ["Revenue", "100", "150"],
        ["Costs", "60", "80"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows, bbox=(0, 0, 300, 100), page_bbox=(0, 0, 612, 792)
    )

    assert accepted is True
    assert reason is None


# --- Text-strategy (borderless) validation gates -------------------------


def test_validate_text_strategy_rejects_fragmented_prose() -> None:
    """Justified narrative reflowed into 1-2 char shards must be rejected."""
    rows = [
        ["Th", "e", "co"],
        ["mp", "an", "y"],
        ["do", "es", "we"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 200, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )

    assert accepted is False
    assert reason == "fragmented_prose"


def test_validate_text_strategy_accepts_complete_word_table() -> None:
    """A non-financial borderless table of complete words stays supported."""
    rows = [
        ["Name", "Role", "Tenure"],
        ["Alice Smith", "Director", "5 years"],
        ["Bob Jones", "Manager", "3 years"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 300, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )

    assert accepted is True
    assert reason is None


def test_validate_text_strategy_accepts_numeric_borderless_table() -> None:
    rows = [
        ["", "FY2023", "FY2024"],
        ["Revenue", "100", "150"],
        ["Costs", "60", "80"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 300, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )

    assert accepted is True
    assert reason is None


def test_validate_lines_strategy_bypasses_text_gates() -> None:
    """Ruled candidates never see the fragment/coherence/text gates."""
    rows = [
        ["Th", "e", "co"],
        ["mp", "an", "y"],
        ["do", "es", "we"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 200, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="lines",
    )

    # The same rows that "text" rejects as fragmented_prose are judged only
    # by the generic gates here (and happen to pass them).
    assert accepted is True
    assert reason is None


def test_validate_legacy_candidate_bypasses_text_gates() -> None:
    """Candidates without a strategy (bare tables, old tuples) are generic."""
    rows = [
        ["Th", "e", "co"],
        ["mp", "an", "y"],
        ["do", "es", "we"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 200, 100),
        page_bbox=(0, 0, 612, 792),
    )

    assert accepted is True
    assert reason is None


def test_validate_text_strategy_rejects_oversized_coverage() -> None:
    """Text candidates covering >50% of the page are narrative frames."""
    rows = [
        ["", "FY2023", "FY2024"],
        ["Revenue", "100", "150"],
        ["Costs", "60", "80"],
    ]
    # ~72% of a 612x792 page — above text_max_page_coverage (0.50) but below
    # the generic max_page_coverage (0.95).
    big_bbox = (0, 0, 500, 700)
    page_bbox = (0, 0, 612, 792)

    accepted, reason = pdf_processor._validate_table_candidate(
        rows, bbox=big_bbox, page_bbox=page_bbox, strategy="text"
    )
    assert accepted is False
    assert reason == "text_page_frame"

    # The same candidate is fine for a ruled/legacy strategy.
    accepted, reason = pdf_processor._validate_table_candidate(
        rows, bbox=big_bbox, page_bbox=page_bbox, strategy="lines"
    )
    assert accepted is True
    assert reason is None


def test_validate_text_strategy_applies_higher_score_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """text_min_table_score gates only text candidates."""
    monkeypatch.setitem(
        pdf_processor.TABLE_CONFIG, "text_min_table_score", 0.99
    )
    rows = [
        ["Name", "Role", "Tenure"],
        ["Alice Smith", "Director", "5 years"],
        ["Bob Jones", "Manager", "3 years"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 300, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )
    assert accepted is False
    assert reason.startswith("low_score:")

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 300, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="lines",
    )
    assert accepted is True
    assert reason is None


def test_validate_text_strategy_handles_empty_and_malformed_cells() -> None:
    """None/blank/non-string cells must not crash the new metrics."""
    rows = [
        ["Revenue", None, ""],
        ["Costs", "60", "80"],
        [None, "", ""],
        [123, "x", "y"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 200, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )

    # Deterministic outcome: "60"/"80"/"x"/"y" style tiny cells push the
    # fragment ratio over the limit — the point is no exception is raised.
    assert accepted is False
    assert reason == "fragmented_prose"


def test_validate_text_gates_use_safe_defaults_for_missing_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absent config keys fall back to the documented defaults."""
    for key in (
        "max_tiny_fragment_ratio",
        "min_coherent_cell_ratio",
        "text_max_page_coverage",
        "text_min_table_score",
    ):
        monkeypatch.delitem(pdf_processor.TABLE_CONFIG, key, raising=False)

    rows = [
        ["Th", "e", "co"],
        ["mp", "an", "y"],
        ["do", "es", "we"],
    ]
    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 200, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )
    assert accepted is False
    assert reason == "fragmented_prose"


def test_validate_text_gates_tolerate_malformed_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-numeric config values fall back to defaults, never raise."""
    monkeypatch.setitem(
        pdf_processor.TABLE_CONFIG, "max_tiny_fragment_ratio", "bogus"
    )
    monkeypatch.setitem(
        pdf_processor.TABLE_CONFIG, "text_max_page_coverage", None
    )

    rows = [
        ["Th", "e", "co"],
        ["mp", "an", "y"],
        ["do", "es", "we"],
    ]
    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0, 0, 200, 100),
        page_bbox=(0, 0, 612, 792),
        strategy="text",
    )
    assert accepted is False
    assert reason == "fragmented_prose"


# --- Containment-aware candidate pruning ---------------------------------


def _validated(table, strategy: str, bbox: tuple) -> tuple:
    """Build the (table, strategy, bbox, rows, snap_tolerance) tuple used
    by _prune_contained_candidates."""
    return (table, strategy, bbox, [], 3.0)


def test_prune_contained_prefers_lines_over_text_container() -> None:
    """A small ruled table inside a large text grid keeps the ruled one."""
    small = _FakeTable(
        rows=[["a", "b"], ["1", "2"]], bbox=(10, 10, 50, 50)
    )
    big = _FakeTable(
        rows=[["x"] * 4] * 4, bbox=(0, 0, 100, 100)
    )
    validated = [
        _validated(small, "lines", small.bbox),
        _validated(big, "text", big.bbox),
    ]

    kept, dropped = pdf_processor._prune_contained_candidates(validated)

    assert [k[0] for k in kept] == [small]
    assert len(dropped) == 1
    assert "contained" in dropped[0][1]


def test_prune_contained_same_strategy_keeps_larger() -> None:
    inner = _FakeTable(rows=[["a"]], bbox=(10, 10, 50, 50))
    outer = _FakeTable(rows=[["a"]] * 6, bbox=(0, 0, 100, 100))
    validated = [
        _validated(inner, "text", inner.bbox),
        _validated(outer, "text", outer.bbox),
    ]

    kept, dropped = pdf_processor._prune_contained_candidates(validated)

    assert [k[0] for k in kept] == [outer]
    assert len(dropped) == 1
    assert dropped[0][1] == "contained_in_same_strategy"


def test_prune_contained_partial_overlap_retains_both() -> None:
    """A candidate <90% inside another is never dropped — larger bbox alone
    is not grounds for removal."""
    inner = _FakeTable(rows=[["a"]], bbox=(0, 0, 60, 60))
    outer = _FakeTable(rows=[["a"]], bbox=(30, 0, 100, 60))
    # inner is only ~50% inside outer.
    validated = [
        _validated(inner, "text", inner.bbox),
        _validated(outer, "text", outer.bbox),
    ]

    kept, dropped = pdf_processor._prune_contained_candidates(validated)

    assert len(kept) == 2
    assert dropped == []


def test_prune_contained_disjoint_candidates_retained() -> None:
    a = _FakeTable(rows=[["a"]], bbox=(0, 0, 50, 50))
    b = _FakeTable(rows=[["b"]], bbox=(200, 200, 250, 250))
    validated = [
        _validated(a, "lines", a.bbox),
        _validated(b, "text", b.bbox),
    ]

    kept, dropped = pdf_processor._prune_contained_candidates(validated)

    assert len(kept) == 2
    assert dropped == []


def test_prune_contained_larger_non_container_does_not_suppress() -> None:
    """A larger candidate that does NOT contain the smaller one leaves it
    alone — containment, not size, drives pruning."""
    small = _FakeTable(rows=[["a", "b"], ["1", "2"]], bbox=(10, 10, 50, 50))
    big_adjacent = _FakeTable(
        rows=[["x"] * 4] * 4, bbox=(60, 0, 160, 100)
    )  # overlaps edge, contains ~nothing of small
    validated = [
        _validated(small, "lines", small.bbox),
        _validated(big_adjacent, "text", big_adjacent.bbox),
    ]

    kept, dropped = pdf_processor._prune_contained_candidates(validated)

    assert len(kept) == 2
    assert dropped == []


def test_prune_contained_logs_removal_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inner = _FakeTable(rows=[["a"]], bbox=(10, 10, 50, 50))
    outer = _FakeTable(rows=[["a"]] * 6, bbox=(0, 0, 100, 100))
    validated = [
        _validated(inner, "lines", inner.bbox),
        _validated(outer, "text", outer.bbox),
    ]

    with caplog.at_level(logging.INFO):
        pdf_processor._prune_contained_candidates(validated)

    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "Table candidate dropped" in m and "contained" in m
        for m in messages
    )


# --- Reference-list detection (glossary / index-navigation) ---------------


def test_glossary_detection_flags_abbreviation_definition_pairs() -> None:
    rows = [
        ["ADM AI", "Application Development and Maintenance Artificial Intelligence"],
        ["AIOps", "Artificial Intelligence for IT Operations"],
        ["APAC", "Asia Pacific"],
        ["CPG", "Consumer-Packaged Goods"],
    ]

    assert pdf_processor._looks_like_glossary(rows) is True


def test_glossary_detection_rejects_financial_two_column_table() -> None:
    rows = [["Revenue", "100"], ["Costs", "60"], ["Profit", "40"]]

    assert pdf_processor._looks_like_glossary(rows) is False


def test_glossary_detection_rejects_table_with_years() -> None:
    rows = [
        ["FY2023", "Revenue grew strongly across segments"],
        ["FY2024", "Costs declined year on year"],
        ["FY2025", "Profit margins expanded further"],
    ]

    assert pdf_processor._looks_like_glossary(rows) is False


@pytest.mark.parametrize(
    "year_cell", ["FY2023", "FY 2023", "FY-2023", "FY2024-25"]
)
def test_glossary_rejects_fy_year_formats_in_label(
    year_cell: str,
) -> None:
    """FY-prefixed and ranged fiscal years count as financial structure."""
    rows = [
        [year_cell, "Revenue grew strongly across all business segments"],
        ["AB", "Another longer explanatory definition text"],
        ["CD", "Third longer explanatory definition text"],
    ]

    assert pdf_processor._looks_like_glossary(rows) is False


def test_glossary_rejects_bare_year_in_definition() -> None:
    """A bare 4-digit year inside a definition also blocks glossary."""
    rows = [
        ["AB", "Revenue grew strongly across segments in 2023"],
        ["CD", "Another longer explanatory definition text"],
        ["EF", "Third longer explanatory definition text"],
    ]

    assert pdf_processor._looks_like_glossary(rows) is False


def test_index_detection_flags_brsr_navigation_grid() -> None:
    rows = [
        ["2-29 Approach to stakeholder engagement", "(cid:891) BRSR"],
        ["2-30 Collective bargaining agreements", "(cid:891) BRSR"],
        ["205-2 Communication and training", "(cid:891) BRSR"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(353.0, 59.0, 540.0, 98.0),
        page_bbox=(0.0, 0.0, 594.0, 756.0),
    )

    assert accepted is False
    assert reason == "index_navigation"


def test_index_detection_flags_page_reference_column() -> None:
    rows = [
        ["(cid:891) BRSR", "157"],
        ["(cid:891) BRSR", "151, 157"],
        ["(cid:891) BRSR", "1 52"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(353.0, 59.0, 540.0, 98.0),
        page_bbox=(0.0, 0.0, 594.0, 756.0),
    )

    assert accepted is False
    assert reason == "index_navigation"


def test_financial_table_with_page_like_numbers_not_rejected() -> None:
    """A label|value financial table must survive the index gate."""
    rows = [["Revenue", "100"], ["Costs", "60"], ["Profit", "40"]]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0.0, 0.0, 200.0, 100.0),
        page_bbox=(0.0, 0.0, 612.0, 792.0),
    )

    assert accepted is True
    assert reason is None


def test_financial_table_with_abbreviations_not_rejected() -> None:
    """Section acronyms inside a genuine financial table are fine."""
    rows = [
        ["Metric", "FY2023", "FY2024"],
        ["BRSR energy intensity", "120", "340"],
        ["GHG emissions", "90", "110"],
        ["Water withdrawal", "55", "60"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0.0, 0.0, 300.0, 100.0),
        page_bbox=(0.0, 0.0, 612.0, 792.0),
    )

    assert accepted is True
    assert reason is None


def test_total_prefixed_financial_rows_not_index() -> None:
    """Repeated 'Total' labels must not count as index-section repetition."""
    rows = [
        ["Total Revenue", "1200"],
        ["Total Costs", "800"],
        ["Total Profit", "400"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0.0, 0.0, 200.0, 100.0),
        page_bbox=(0.0, 0.0, 612.0, 792.0),
    )

    assert accepted is True
    assert reason is None


def test_definition_list_serialization_has_no_columns_header() -> None:
    rows = [
        ["ADM AI", "Application Development and Maintenance Artificial Intelligence"],
        ["AIOps", "Artificial Intelligence for IT Operations"],
    ]

    out = pdf_processor._serialize_definition_list(rows)

    assert "Columns:" not in out
    assert "ADM AI -> Application Development" in out
    assert "AIOps -> Artificial Intelligence for IT Operations" in out


# --- Phase 4: cover-layout gate and cid-artifact index fix ----------------


def test_validate_text_strategy_rejects_cover_layout() -> None:
    """Foundation-style sparse cover grid: <6 rows, no numbers, fill<0.75."""
    rows = [
        ["Infosys", "Foundation"],
        ["", "2024-25"],
        ["Amplifying", ""],
        ["n Potential", ""],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(138.0, 143.0, 516.0, 497.0),
        page_bbox=(0.0, 0.0, 1224.0, 792.0),
        strategy="text",
    )

    assert accepted is False
    assert reason == "cover_layout"


def test_cover_layout_rule_does_not_apply_to_lines() -> None:
    """The same sparse grid is judged only by generic gates for 'lines'."""
    rows = [
        ["Infosys", "Foundation"],
        ["", "2024-25"],
        ["Amplifying", ""],
        ["n Potential", ""],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(138.0, 143.0, 516.0, 497.0),
        page_bbox=(0.0, 0.0, 1224.0, 792.0),
        strategy="lines",
    )

    assert reason != "cover_layout"


def test_small_borderless_financial_table_not_cover_rejected() -> None:
    """A small borderless table WITH numbers is not a cover layout."""
    rows = [
        ["", "FY2023", "FY2024"],
        ["Revenue", "100", "150"],
        ["Costs", "160", "180"],
        ["Profit", "140", "170"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(0.0, 0.0, 300.0, 120.0),
        page_bbox=(0.0, 0.0, 612.0, 792.0),
        strategy="text",
    )

    assert accepted is True
    assert reason is None


def test_financial_table_with_cid_artifacts_not_index_rejected() -> None:
    """(cid:NNNN) glyphs inside numbers must not mark a table as an index."""
    rows = [
        ["", "As at March 31, 2025", "As at March 31, 2024"],
        ["Advances", "6,233", "2,383"],
        ["Less provision", "17(cid:1008)967", "5,8(cid:1008)"],
        ["Net block", "2,317", "1,811"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(92.0, 103.0, 547.0, 331.0),
        page_bbox=(0.0, 0.0, 594.0, 756.0),
    )

    assert accepted is True
    assert reason is None


def test_index_detection_still_rejects_brsr_with_cid_glyph() -> None:
    """BRSR cross-reference grids remain rejected after the cid: fix."""
    rows = [
        ["(cid:891) BRSR", "157"],
        ["(cid:891) BRSR", "151, 157"],
        ["(cid:891) BRSR", "1 52"],
        ["(cid:891) BRSR", "140, 141"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(353.0, 59.0, 540.0, 200.0),
        page_bbox=(0.0, 0.0, 594.0, 756.0),
    )

    assert accepted is False
    assert reason == "index_navigation"


# --- Phase 5: acronym-token letter requirement ----------------------------


def test_pure_numeric_tokens_do_not_trigger_index_repetition() -> None:
    """Repeated (cid:NNNN) digit-runs are not acronym repetition."""
    rows = [
        ["", "2025", "2024"],
        ["Advances", "100", "17(cid:1008)9"],
        ["Less provision", "200", "5(cid:1008)8"],
        ["Net block", "300", "2(cid:1008)3"],
        ["Total", "600", "4(cid:1008)0"],
    ]

    assert pdf_processor._looks_like_index_grid(rows) is False


def test_page_212_style_cid_table_not_index_rejected() -> None:
    """A financial table whose cells contain (cid:1008) artifacts must not
    be rejected as index_navigation (p212 cand1 regression)."""
    rows = [
        ["", "2025", "2024"],
        ["Advances", "100", "17(cid:1008)9"],
        ["Less provision", "200", "5(cid:1008)8"],
        ["Net block", "300", "2(cid:1008)3"],
        ["Total", "600", "4(cid:1008)0"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows,
        bbox=(92.0, 103.0, 547.0, 331.0),
        page_bbox=(0.0, 0.0, 594.0, 756.0),
    )

    assert accepted is True
    assert reason is None


def test_genuine_acronym_repetition_still_triggers_index() -> None:
    """Alphabetic section acronyms (BRSR) still drive index detection."""
    rows = [
        ["(cid:891) BRSR", "127"],
        ["(cid:891) BRSR", "128"],
        ["(cid:891) BRSR", "129"],
        ["(cid:891) BRSR", "130"],
    ]

    assert pdf_processor._looks_like_index_grid(rows) is True


def test_repeated_numeric_years_do_not_trigger_acronym_repetition() -> None:
    rows = [
        ["2024", "100"],
        ["2024", "200"],
        ["2024", "300"],
        ["2024", "400"],
    ]

    assert pdf_processor._looks_like_index_grid(rows) is False


def test_extract_preserves_prose_when_candidate_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected table candidate must not remove its text from the page prose."""
    pdf_path = _write_pdf(tmp_path / "reject.pdf", ["placeholder"])

    # A single-column narrative box that the validator should reject (too_few_cols).
    narrative_table = _FakeTable(
        rows=[
            ["Management discussion and analysis of the period."],
            ["The company performed well across all divisions."],
        ],
        bbox=(0, 0, 500, 700),
    )
    page = _FakePlumberPage(
        full_text="Management discussion and analysis of the period.\n"
        "The company performed well across all divisions.\n"
        "Footer note.",
        non_table_text=(
            "Management discussion and analysis of the period.\n"
            "The company performed well across all divisions.\n"
            "Footer note."
        ),
        tables=[narrative_table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[
                _TextPage(
                    "Management discussion and analysis of the period.\n"
                    "The company performed well across all divisions.\n"
                    "Footer note."
                )
            ],
        ),
    )

    docs = extract_pdf_text(pdf_path)

    content = docs[0].page_content
    # No table block should appear.
    assert "Columns:" not in content
    # All original prose is preserved.
    assert "Management discussion and analysis of the period." in content
    assert "The company performed well across all divisions." in content
    assert "Footer note." in content


def test_extract_runs_dual_detection_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ruled and borderless passes are invoked with explicit settings."""
    pdf_path = _write_pdf(tmp_path / "dual.pdf", ["placeholder"])

    seen_settings: list[dict | None] = []

    class _RecordingPage(_FakePlumberPage):
        def find_tables(self, table_settings: dict | None = None) -> list:
            seen_settings.append(table_settings)
            return []

    page = _RecordingPage()
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("Plain prose.")]
        ),
    )

    extract_pdf_text(pdf_path)

    assert len(seen_settings) == 2
    assert seen_settings[0] is not None
    assert seen_settings[1] is not None
    strategies = {s.get("vertical_strategy") for s in seen_settings if s}
    assert strategies == {"lines", "text"}


# --- Corrective-update tests -------------------------------------------------


def test_serialize_table_period_on_second_header_row() -> None:
    """Period row below the scope row still reconstructs year for every column."""
    rows = [
        ["", "Standalone", "Consolidated", "Standalone", "Consolidated"],
        ["", "FY2023", "", "FY2024", ""],
        ["Total revenue", "1,200", "3,400", "1,500", "4,000"],
    ]

    result = serialize_table(rows)

    assert "FY2023 Consolidated" in result
    assert "FY2024 Consolidated" in result
    assert "Total revenue -> FY2023 Standalone: 1,200 | FY2023 Consolidated: 3,400 | FY2024 Standalone: 1,500 | FY2024 Consolidated: 4,000" in result


def test_serialize_table_scope_on_second_header_row() -> None:
    """Scope row below the period row still assigns scope to every value."""
    rows = [
        ["", "FY2023", "", "FY2024", ""],
        ["", "Standalone", "Consolidated", "Standalone", "Consolidated"],
        ["Total revenue", "1,200", "3,400", "1,500", "4,000"],
    ]

    result = serialize_table(rows)

    assert "FY2023 Standalone" in result
    assert "FY2024 Consolidated" in result
    assert "Total revenue -> FY2023 Standalone: 1,200 | FY2023 Consolidated: 3,400 | FY2024 Standalone: 1,500 | FY2024 Consolidated: 4,000" in result


def test_serialize_table_ambiguous_blank_header_not_invented() -> None:
    """A value column with no header token must not receive a guessed key."""
    rows = [
        ["", "FY2023", ""],
        ["Revenue", "100", "200"],
    ]

    result = serialize_table(rows)

    # The third value (200) has no header; it is emitted bare, never invented.
    assert "Revenue -> FY2023: 100 | 200" in result
    # No bogus header token is glued onto the bare value.
    assert "FY2023: 200" not in result


def test_serialize_table_single_cell_section_label_preserved_as_content() -> None:
    """A single-cell section label (e.g. "ASSETS") must not become a header."""
    rows = [
        ["ASSETS", "", ""],
        ["", "FY2023", "FY2024"],
        ["Cash", "10", "20"],
    ]

    result = serialize_table(rows)

    # ASSETS is preserved as a data row, not folded into Columns.
    assert "ASSETS" in result
    assert "Columns: ASSETS" not in result
    assert "Cash -> FY2023: 10 | FY2024: 20" in result


def test_text_excluding_boxes_filter_failure_preserves_prose() -> None:
    """When page.filter() raises, the original page text must be kept."""

    class _FilterExplodingPage(_FakePlumberPage):
        def filter(self, _predicate):
            raise RuntimeError("filter unsupported")

    page = _FilterExplodingPage(
        full_text="Intro paragraph.\nTotal revenue 1,200 3,400\nFootnotes.",
        tables=[
            _FakeTable(
                rows=[
                    ["", "FY2023"],
                    ["Total revenue", "1,200"],
                ],
                bbox=(0, 0, 10, 10),
            )
        ],
    )

    text = pdf_processor._text_excluding_boxes(page, [(0, 0, 10, 10)])

    # Prose is preserved; table figures may also appear (duplication accepted).
    assert "Intro paragraph." in text
    assert "Footnotes." in text
    assert "Total revenue" in text


def test_extract_mixed_accepted_and_rejected_preserves_rejected_prose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected candidate's prose survives alongside an accepted table."""
    pdf_path = _write_pdf(tmp_path / "mixed.pdf", ["placeholder"])

    accepted = _FakeTable(
        rows=[
            ["", "FY2023", "FY2024"],
            ["Revenue", "100", "150"],
        ],
        bbox=(0, 0, 200, 50),
    )
    rejected = _FakeTable(
        rows=[
            ["A single long narrative sentence about the period results."],
            ["Another paragraph describing operational highlights of the year."],
        ],
        bbox=(0, 60, 500, 120),
    )
    page = _FakePlumberPage(
        full_text="A single long narrative sentence about the period results.\n"
        "Another paragraph describing operational highlights of the year.\n"
        "Footnote text.",
        non_table_text=(
            "A single long narrative sentence about the period results.\n"
            "Another paragraph describing operational highlights of the year.\n"
            "Footnote text."
        ),
        tables=[accepted, rejected],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[
                _TextPage(
                    "A single long narrative sentence about the period results.\n"
                    "Another paragraph describing operational highlights of the year.\n"
                    "Footnote text."
                )
            ],
        ),
    )

    docs = extract_pdf_text(pdf_path)

    content = docs[0].page_content
    # Accepted table is serialised.
    assert "Revenue -> FY2023: 100 | FY2024: 150" in content
    # Rejected narrative prose is preserved, not serialised as a table.
    assert "A single long narrative sentence about the period results." in content
    assert "Another paragraph describing operational highlights of the year." in content
    assert "Footnote text." in content


def test_validate_rejects_glossary_like_candidate() -> None:
    """Term/Definition layouts dominated by long prose cells are rejected."""
    glossary = [
        ["Term", "Definition"],
        ["EBITDA", "Earnings before interest, taxes, depreciation and amortisation adjusted for non-recurring items."],
        ["CAGR", "Compound annual growth rate measured over the full five-year period ending March 31, 2024."],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        glossary, bbox=(0, 0, 400, 200), page_bbox=(0, 0, 612, 792)
    )

    assert accepted is False
    assert reason == "prose_heavy"


def test_validate_accepts_short_value_text_table() -> None:
    """A text-heavy table with short values must not be rejected as prose-heavy."""
    rows = [
        ["Name", "City", "Years"],
        ["Alice Smith", "Mumbai", "5"],
        ["Bob Jones", "Delhi", "3"],
    ]

    accepted, reason = pdf_processor._validate_table_candidate(
        rows, bbox=(0, 0, 300, 100), page_bbox=(0, 0, 612, 792)
    )

    assert accepted is True
    assert reason is None


# ---------------------------------------------------------------------------
# Merged-header geometry reconstruction (Grid A / Grid B)
# ---------------------------------------------------------------------------
# These tests use table doubles that expose the real pdfplumber 0.11.11
# surface: ``cells`` (flat bbox tuples), ``rows`` (objects with ``.cells``
# bbox-tuple-or-None slots aligned to sorted unique x0 values) and a single
# ``extract()`` whose output is aligned positionally with ``rows``.


class _FakeGeomRow:
    """Mimics pdfplumber's Row: .cells holds bbox tuples or None."""

    def __init__(self, cells: list) -> None:
        self.cells = cells
        present = [c for c in cells if c is not None]
        if present:
            self.bbox = (
                min(c[0] for c in present),
                min(c[1] for c in present),
                max(c[2] for c in present),
                max(c[3] for c in present),
            )
        else:
            self.bbox = (0.0, 0.0, 0.0, 0.0)


class _GeomTable:
    """Mimics pdfplumber's Table for the geometry pipeline."""

    def __init__(self, cells: list, rows: list, extract_rows: list) -> None:
        self.cells = cells
        self.rows = rows
        self._extract_rows = extract_rows
        self.extract_calls = 0
        self.bbox = (
            min(c[0] for c in cells),
            min(c[1] for c in cells),
            max(c[2] for c in cells),
            max(c[3] for c in cells),
        )

    def extract(self) -> list:
        self.extract_calls += 1
        return [list(r) for r in self._extract_rows]


def _build_geom_table(specs: list[tuple]) -> _GeomTable:
    """
    Build a geometry-aware table double.

    ``specs`` is a list of ``(x0, top, x1, bottom, text)`` physical cells.
    Row grouping (exact ``top``) and column slots (sorted unique ``x0``)
    replicate pdfplumber's ``_get_rows_or_cols``; ``extract()`` output is
    aligned positionally with ``Row.cells`` — None slots stay None, cells
    with empty text yield "".
    """
    cells = [(x0, top, x1, bottom) for x0, top, x1, bottom, _ in specs]
    xs = sorted({c[0] for c in cells})
    tops = sorted({c[1] for c in cells})
    text_of = {
        (x0, top, x1, bottom): text
        for x0, top, x1, bottom, text in specs
    }
    rows = []
    for top in tops:
        row_cells = [
            next((c for c in cells if c[1] == top and c[0] == x), None)
            for x in xs
        ]
        rows.append(_FakeGeomRow(row_cells))
    extract_rows = [
        [text_of.get(cell, "") if cell is not None else None for cell in row.cells]
        for row in rows
    ]
    return _GeomTable(cells, rows, extract_rows)


def _h_merge_specs() -> list[tuple]:
    """'FY2023' merged horizontally over columns 1-2 of a 2-row table."""
    return [
        (0, 0, 100, 20, "Item"),
        (100, 0, 300, 20, "FY2023"),
        (0, 20, 100, 40, "Revenue"),
        (100, 20, 200, 40, "100"),
        (200, 20, 300, 40, "200"),
    ]


def test_geometry_grid_builds_for_simple_table() -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)

    assert grid is not None
    assert grid["n_rows"] == 2
    assert grid["n_cols"] == 3
    # The merged cell's origin text is propagated to its covered slot.
    assert grid["text"][0] == ["Item", "FY2023", "FY2023"]
    # Both covered slots point at the same physical cell (index 1).
    assert grid["cell_index"][0][1] == grid["cell_index"][0][2] == 1


def test_geometry_grid_preserves_none_and_empty_string() -> None:
    specs = [
        (0, 0, 100, 20, "A"),
        (100, 0, 200, 20, ""),   # physical cell with NO text -> ""
        (200, 0, 300, 20, "C"),
        (0, 20, 100, 40, "D"),
        (100, 20, 200, 40, "E"),
        # no physical cell at row 1, column 2 -> stays None
    ]
    table = _build_geom_table(specs)
    rows = table.extract()

    # extract() itself keeps the distinction.
    assert rows[0][1] == ""
    assert rows[1][2] is None

    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)

    assert grid is not None
    assert grid["text"][0][1] == ""
    assert grid["text"][0][1] is not None
    assert grid["text"][1][2] is None
    assert grid["cell_index"][1][2] == -1


def test_geometry_grid_missing_tolerance_returns_none() -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    assert pdf_processor._build_occupancy_grid(table, rows, None, 1.5) is None


def test_geometry_grid_rejects_off_grid_far_edge() -> None:
    specs = _h_merge_specs()
    # Corrupt the merged cell's far edge so it matches no column boundary.
    specs[1] = (100, 0, 250, 20, "FY2023")
    table = _build_geom_table(specs)
    rows = table.extract()

    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)

    assert grid is None
    # The same rows still serialise through the conservative fallback.
    fallback = serialize_table(rows)
    assert "FY2023: 100" in fallback


def test_geometry_grid_rejects_overlapping_cells() -> None:
    specs = [
        (0, 0, 100, 20, "A"),
        (50, 0, 150, 20, "B"),   # overlaps the first cell by 50x20
        (0, 20, 100, 40, "C"),
        (100, 20, 200, 40, "D"),
    ]
    table = _build_geom_table(specs)
    rows = table.extract()

    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)

    assert grid is None


def test_serialize_table_horizontal_merge_via_grid() -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()
    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)

    result = serialize_table(rows, occupancy_grid=grid)

    # The covered column receives the merged header's text positionally.
    assert "Revenue -> FY2023: 100 | FY2023: 200" in result


def test_serialize_table_vertical_merge_no_duplicate_header() -> None:
    """
    'Item' spans header rows 0-1 in column 0; row 1 column 3 is genuinely
    uncovered, so fill-forward must NOT invent 'Consolidated' there.
    """
    specs = [
        (0, 0, 100, 40, "Item"),        # vertical span rows 0-1, col 0
        (100, 0, 200, 20, "FY2023"),
        (200, 0, 300, 20, "FY2024"),
        (300, 0, 400, 20, "FY2025"),
        (100, 20, 200, 40, "Standalone"),
        (200, 20, 300, 40, "Consolidated"),
        # row 1, col 3 intentionally absent
        (0, 40, 100, 60, "Revenue"),
        (100, 40, 200, 60, "100"),
        (200, 40, 300, 60, "200"),
        (300, 40, 400, 60, "300"),
    ]
    table = _build_geom_table(specs)
    rows = table.extract()
    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)
    assert grid is not None

    result = serialize_table(rows, occupancy_grid=grid)

    # Vertically merged 'Item' appears once, not 'Item Item'.
    assert "Columns: Item | FY2023 Standalone | FY2024 Consolidated | FY2025" in result
    assert "Item Item" not in result
    # The uncovered column keeps only its own header — no guessed scope.
    assert "FY2025: 300" in result
    assert "FY2025 Consolidated" not in result


def test_serialize_table_rectangular_merge() -> None:
    """A 2x2 merged cell covers rows 0-1 and columns 0-1."""
    specs = [
        (0, 0, 200, 40, "FY2023"),      # rectangular span
        (200, 0, 300, 20, "FY2024"),
        (300, 0, 400, 20, "FY2025"),
        (200, 20, 300, 40, "Standalone"),
        (300, 20, 400, 40, "Consolidated"),
        (0, 40, 100, 60, "Revenue"),
        (100, 40, 200, 60, "100"),
        (200, 40, 300, 60, "200"),
        (300, 40, 400, 60, "300"),
    ]
    table = _build_geom_table(specs)
    rows = table.extract()
    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)
    assert grid is not None

    result = serialize_table(rows, occupancy_grid=grid)

    assert "FY2024 Standalone" in result
    assert "FY2025 Consolidated" in result
    # The span's text is not duplicated within a single column header.
    assert "FY2023 FY2023" not in result
    # Column 1 is covered by the FY2023 span; columns 2-3 carry their own
    # period+scope headers.
    assert (
        "Revenue -> FY2023: 100 | FY2024 Standalone: 200 | "
        "FY2025 Consolidated: 300"
    ) in result


def test_serialize_table_keeps_repeated_labels_from_separate_cells() -> None:
    """Two DIFFERENT physical cells both labelled 'FY2023' are both kept."""
    specs = [
        (0, 0, 100, 20, "Item"),
        (100, 0, 200, 20, "FY2023"),
        (200, 0, 300, 20, "FY2024"),
        (0, 20, 100, 40, ""),            # empty-text cell in row 1
        (100, 20, 200, 40, "FY2023"),    # separate physical cell, same label
        (200, 20, 300, 40, "Consolidated"),
        (0, 40, 100, 60, "Revenue"),
        (100, 40, 200, 60, "100"),
        (200, 40, 300, 60, "200"),
    ]
    table = _build_geom_table(specs)
    rows = table.extract()
    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)
    assert grid is not None

    result = serialize_table(rows, occupancy_grid=grid)

    # Same text, different physical cells -> both tokens preserved.
    assert "FY2023 FY2023" in result


def test_serialize_table_falls_back_when_grid_invalid() -> None:
    specs = _h_merge_specs()
    # Corrupt the merged cell's far edge so geometry validation rejects it.
    specs[1] = (100, 0, 250, 20, "FY2023")
    table = _build_geom_table(specs)
    rows = table.extract()

    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)
    assert grid is None

    # serialize_table receives None and must behave exactly like the
    # pre-geometry text-only path.
    assert serialize_table(rows, occupancy_grid=grid) == serialize_table(rows)
    assert "FY2023: 100" in serialize_table(rows)


def test_extract_calls_table_extract_exactly_once_for_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _write_pdf(tmp_path / "geom.pdf", ["placeholder"])

    table = _build_geom_table(_h_merge_specs())
    page = _FakePlumberPage(
        full_text="Revenue figures",
        non_table_text="Notes: all figures in USD millions.",
        tables=[table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("Revenue figures")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert table.extract_calls == 1
    assert "Notes: all figures in USD millions." in docs[0].page_content
    assert "FY2023: 200" in docs[0].page_content


def test_extract_rejected_geometry_table_preserves_prose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A geometry table that fails validation keeps its prose untouched."""
    pdf_path = _write_pdf(tmp_path / "geom_reject.pdf", ["placeholder"])

    # Single-column narrative -> rejected as too_few_cols before geometry.
    narrative_specs = [
        (0, 0, 500, 20, "Management discussion and analysis."),
        (0, 20, 500, 40, "The company performed well."),
        (0, 40, 500, 60, "Across all divisions."),
    ]
    table = _build_geom_table(narrative_specs)
    page = _FakePlumberPage(
        full_text=(
            "Management discussion and analysis.\n"
            "The company performed well.\n"
            "Across all divisions.\nFootnote."
        ),
        non_table_text=(
            "Management discussion and analysis.\n"
            "The company performed well.\n"
            "Across all divisions.\nFootnote."
        ),
        tables=[table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False,
            pages=[
                _TextPage(
                    "Management discussion and analysis.\n"
                    "The company performed well.\n"
                    "Across all divisions.\nFootnote."
                )
            ],
        ),
    )

    docs = extract_pdf_text(pdf_path)

    content = docs[0].page_content
    assert "Columns:" not in content
    assert "Management discussion and analysis." in content
    assert "Footnote." in content


# ---------------------------------------------------------------------------
# Review-defect regression tests (fill-forward bypass, exception isolation,
# span-tolerance validation)
# ---------------------------------------------------------------------------


def test_merge_headers_with_srcs_never_fills_uncovered_slot() -> None:
    """An empty reconstructed slot must stay empty — no neighbour guessing."""
    header_rows = [
        ["Item", "FY2023", "FY2024", "FY2025"],
        ["Item", "Standalone", "Consolidated", ""],
    ]
    srcs = [
        [0, 1, 2, 3],
        [0, 4, 5, -1],   # column 3 uncovered by any physical cell
    ]

    merged = pdf_processor._merge_headers(header_rows, srcs)

    assert merged == [
        "Item",
        "FY2023 Standalone",
        "FY2024 Consolidated",
        "FY2025",
    ]
    assert "FY2025 Consolidated" not in " ".join(merged)


def test_merge_headers_with_srcs_dedups_same_cell_vertical_span() -> None:
    """A vertically merged header contributes its text once per column."""
    header_rows = [
        ["Item", "FY2023"],
        ["Item", "Standalone"],
    ]
    srcs = [
        [0, 1],   # cell 0 spans both rows in column 0
        [0, 2],
    ]

    merged = pdf_processor._merge_headers(header_rows, srcs)

    assert merged == ["Item", "FY2023 Standalone"]
    assert "Item Item" not in " ".join(merged)


def test_merge_headers_with_srcs_keeps_identical_labels_from_distinct_cells() -> None:
    """Same text from DIFFERENT physical cells is preserved, not deduped."""
    header_rows = [
        ["Item", "FY2023", "FY2024"],
        ["", "FY2023", "Consolidated"],
    ]
    srcs = [
        [0, 1, 2],
        [3, 4, 5],   # cell 4 is a different physical cell than cell 1
    ]

    merged = pdf_processor._merge_headers(header_rows, srcs)

    assert merged[1] == "FY2023 FY2023"
    assert merged[2] == "FY2024 Consolidated"


def test_merge_headers_without_srcs_preserves_legacy_fill_forward() -> None:
    """With header_srcs=None the legacy carry-forward behaviour is unchanged."""
    header_rows = [
        ["", "FY2023", ""],
        ["", "Standalone", "Consolidated"],
    ]

    merged = pdf_processor._merge_headers(header_rows)
    merged_explicit_none = pdf_processor._merge_headers(header_rows, None)

    # Legacy fill-forward still carries 'FY2023' into the blank and merges
    # it with 'Consolidated' — the pre-geometry behaviour, preserved.
    assert merged == merged_explicit_none
    assert merged[2] == "FY2023 Consolidated"


def test_serialize_table_grid_path_does_not_invent_uncovered_scope() -> None:
    """End-to-end: validated spans propagate, uncovered columns stay bare."""
    specs = [
        (0, 0, 100, 40, "Item"),
        (100, 0, 200, 20, "FY2023"),
        (200, 0, 300, 20, "FY2024"),
        (300, 0, 400, 20, "FY2025"),
        (100, 20, 200, 40, "Standalone"),
        (200, 20, 300, 40, "Consolidated"),
        (0, 40, 100, 60, "Revenue"),
        (100, 40, 200, 60, "100"),
        (200, 40, 300, 60, "200"),
        (300, 40, 400, 60, "300"),
    ]
    table = _build_geom_table(specs)
    rows = table.extract()
    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)
    assert grid is not None

    result = serialize_table(rows, occupancy_grid=grid)

    # The vertically merged 'Item' appears once.
    assert "Columns: Item |" in result
    assert "Item Item" not in result
    # The uncovered last column gets NO invented 'Consolidated' scope.
    assert "FY2025 Consolidated" not in result
    assert "FY2025: 300" in result


class _ExplodingRowsTable:
    """Candidate whose geometry inspection (.rows) raises at access time."""

    def __init__(self) -> None:
        self.cells = [(0, 0, 10, 10)]
        self.bbox = (400.0, 0.0, 500.0, 60.0)
        self.extract_calls = 0

    @property
    def rows(self):
        raise RuntimeError("rows inspection boom")

    def extract(self) -> list:
        self.extract_calls += 1
        return [
            ["Item", "FY2023", "FY2024"],
            ["Revenue", "100", "200"],
            ["Costs", "60", "80"],
        ]


def test_geometry_exception_isolated_per_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A geometry failure degrades only its own candidate to legacy merge."""
    import logging

    pdf_path = _write_pdf(tmp_path / "geom_isolated.pdf", ["placeholder"])

    bad_table = _ExplodingRowsTable()
    good_table = _build_geom_table(_h_merge_specs())
    page = _FakePlumberPage(
        full_text="figures",
        non_table_text="Notes.",
        tables=[bad_table, good_table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("figures")]
        ),
    )

    with caplog.at_level(logging.WARNING):
        docs = extract_pdf_text(pdf_path)

    content = docs[0].page_content
    # extract() ran exactly once per candidate — geometry failure did not
    # trigger a second extraction.
    assert bad_table.extract_calls == 1
    assert good_table.extract_calls == 1
    # The bad candidate still serialised via the legacy text-only merge.
    assert "FY2024: 200" in content
    # The later valid candidate was still processed through Grid B.
    assert "FY2023: 200" in content
    # A concise warning was logged for the geometry failure.
    assert "Geometry reconstruction failed" in caplog.text


def test_occupancy_grid_rejects_invalid_span_tolerance() -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    assert pdf_processor._build_occupancy_grid(table, rows, 3.0, None) is None
    assert pdf_processor._build_occupancy_grid(table, rows, 3.0, "bogus") is None
    assert pdf_processor._build_occupancy_grid(table, rows, None, 1.5) is None
    # A valid tolerance still builds the grid.
    assert pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5) is not None


def test_extract_missing_span_tolerance_config_uses_legacy_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing span_tolerance disables geometry; ambiguous blanks stay unlabelled."""
    pdf_path = _write_pdf(tmp_path / "no_span_tol.pdf", ["placeholder"])
    monkeypatch.delitem(pdf_processor.TABLE_CONFIG, "span_tolerance")

    table = _build_geom_table(_h_merge_specs())
    page = _FakePlumberPage(
        full_text="figures",
        non_table_text="Notes.",
        tables=[table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("figures")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    # extract() ran exactly once; geometry was disabled for the candidate.
    assert table.extract_calls == 1
    assert "Columns:" in docs[0].page_content
    # Without validated geometry the trailing blank header stays empty:
    # the first value keeps its period, the ambiguous second stays bare.
    assert "FY2023: 100" in docs[0].page_content
    assert "200" in docs[0].page_content
    assert "FY2023: 200" not in docs[0].page_content
    # Prose outside the table is preserved.
    assert "Notes." in docs[0].page_content


def test_extract_malformed_span_tolerance_config_uses_legacy_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-numeric span_tolerance disables geometry for all candidates."""
    pdf_path = _write_pdf(tmp_path / "bad_span_tol.pdf", ["placeholder"])
    monkeypatch.setitem(pdf_processor.TABLE_CONFIG, "span_tolerance", "bogus")

    table = _build_geom_table(_h_merge_specs())
    page = _FakePlumberPage(
        full_text="figures",
        non_table_text="Notes.",
        tables=[table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("figures")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert table.extract_calls == 1
    assert "Columns:" in docs[0].page_content


# ---------------------------------------------------------------------------
# Defensive-hardening regression tests (provenance mismatch, tolerance range)
# ---------------------------------------------------------------------------


def test_merge_headers_rejects_mismatched_srcs_length() -> None:
    """Mismatched provenance must raise, never silently fill-forward."""
    header_rows = [
        ["Item", "FY2023"],
        ["Item", "Standalone"],
    ]
    mismatched_srcs = [[0, 1]]  # one src row for two header rows

    with pytest.raises(ValueError, match="header_srcs"):
        pdf_processor._merge_headers(header_rows, mismatched_srcs)


def test_merge_headers_matching_srcs_still_dedups() -> None:
    """Sanity check: correctly aligned provenance keeps working."""
    header_rows = [
        ["Item", "FY2023"],
        ["Item", "Standalone"],
    ]
    srcs = [[0, 1], [0, 2]]

    assert pdf_processor._merge_headers(header_rows, srcs) == [
        "Item",
        "FY2023 Standalone",
    ]


def test_merge_headers_none_srcs_legacy_unchanged() -> None:
    """header_srcs=None preserves the original fill-forward behaviour."""
    header_rows = [
        ["", "FY2023", ""],
        ["", "Standalone", "Consolidated"],
    ]

    merged = pdf_processor._merge_headers(header_rows, None)

    assert merged[2] == "FY2023 Consolidated"


@pytest.mark.parametrize(
    "bad_value",
    [-1.0, float("nan"), float("inf"), float("-inf")],
    ids=["negative", "nan", "inf", "-inf"],
)
def test_occupancy_grid_rejects_invalid_snap_tolerance(bad_value) -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    assert (
        pdf_processor._build_occupancy_grid(table, rows, bad_value, 1.5)
        is None
    )


@pytest.mark.parametrize(
    "bad_value",
    [-1.0, float("nan"), float("inf"), float("-inf")],
    ids=["negative", "nan", "inf", "-inf"],
)
def test_occupancy_grid_rejects_invalid_span_tolerance(bad_value) -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    assert (
        pdf_processor._build_occupancy_grid(table, rows, 3.0, bad_value)
        is None
    )


def test_occupancy_grid_zero_tolerance_exact_match() -> None:
    """Zero tolerance is valid: it requires exact coordinate equality."""
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    # The fixture's coordinates are exact, so zero tolerance still builds.
    assert pdf_processor._build_occupancy_grid(table, rows, 0.0, 0.0) is not None
    # And a non-zero snap with zero span still works on exact geometry.
    assert pdf_processor._build_occupancy_grid(table, rows, 3.0, 0.0) is not None


def test_occupancy_grid_valid_positive_tolerance() -> None:
    table = _build_geom_table(_h_merge_specs())
    rows = table.extract()

    grid = pdf_processor._build_occupancy_grid(table, rows, 3.0, 1.5)

    assert grid is not None


def test_extract_nonfinite_span_tolerance_config_uses_legacy_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NaN span_tolerance in config disables geometry for all candidates."""
    pdf_path = _write_pdf(tmp_path / "nan_span_tol.pdf", ["placeholder"])
    monkeypatch.setitem(
        pdf_processor.TABLE_CONFIG, "span_tolerance", float("nan")
    )

    table = _build_geom_table(_h_merge_specs())
    page = _FakePlumberPage(
        full_text="figures",
        non_table_text="Notes.",
        tables=[table],
    )
    _install_fake_plumber(monkeypatch, [page])
    monkeypatch.setattr(
        pdf_processor,
        "PdfReader",
        lambda _path: SimpleNamespace(
            is_encrypted=False, pages=[_TextPage("figures")]
        ),
    )

    docs = extract_pdf_text(pdf_path)

    assert table.extract_calls == 1
    assert "Columns:" in docs[0].page_content


# ---------------------------------------------------------------------------
# Focused tests for the five serialize_table failure fixes
# ---------------------------------------------------------------------------


def test_looks_like_header_row_rejects_ragged_data_row() -> None:
    """A data row with a stray text cell next to numbers is not a header."""
    assert not pdf_processor._looks_like_header_row(["Revenue", "120", "extra"])
    assert not pdf_processor._looks_like_header_row(
        ["Total revenue", "1,200", "3,400"]
    )


def test_looks_like_header_row_accepts_genuine_and_year_headers() -> None:
    """Genuine text headers — including bare-year columns — stay header-like."""
    assert pdf_processor._looks_like_header_row(["Item", "FY2023"])
    assert pdf_processor._looks_like_header_row(["Item", "2023", "2024"])
    assert pdf_processor._looks_like_header_row(
        ["", "Standalone", "Consolidated", "Standalone", "Consolidated"]
    )
    # Single-cell section labels are still not headers.
    assert not pdf_processor._looks_like_header_row(["ASSETS", "", ""])


def test_split_header_rows_skips_leading_section_label() -> None:
    """A leading 'ASSETS' label stays data; a later header row is found."""
    rows = [
        ["ASSETS", "", ""],
        ["", "FY2023", "FY2024"],
        ["Cash", "10", "20"],
    ]

    header_rows, data_rows, header_pos = pdf_processor._split_header_rows(rows)

    assert header_pos == [1]
    assert header_rows == [["", "FY2023", "FY2024"]]
    assert data_rows == [["ASSETS", "", ""], ["Cash", "10", "20"]]


def test_split_header_rows_ordinary_table_unchanged() -> None:
    """Ordinary tables keep the original prefix-header behaviour."""
    rows = [
        ["", "FY2023", "", "FY2024", ""],
        ["", "Standalone", "Consolidated", "Standalone", "Consolidated"],
        ["Revenue", "100", "200", "300", "400"],
    ]

    header_rows, data_rows, header_pos = pdf_processor._split_header_rows(rows)

    assert header_pos == [0, 1]
    assert header_rows == rows[:2]
    assert data_rows == [rows[2]]


def test_merge_headers_orders_period_before_scope() -> None:
    """Recognised period/scope tokens serialise period-first either way."""
    # Scope on row 0, period on row 1 -> still 'FY2023 Standalone'.
    assert pdf_processor._merge_headers(
        [["", "Standalone"], ["", "FY2023"]]
    ) == ["", "FY2023 Standalone"]
    # Period on row 0, scope on row 1 -> unchanged.
    assert pdf_processor._merge_headers(
        [["", "FY2023"], ["", "Standalone"]]
    ) == ["", "FY2023 Standalone"]


def test_merge_headers_does_not_reorder_other_text() -> None:
    """Columns containing non period/scope text keep row order."""
    merged = pdf_processor._merge_headers(
        [["Alpha", "FY2023"], ["Standalone", "Total FY2024"]]
    )
    # 'Total FY2024' is not a pure period/scope token -> no reordering.
    assert merged[1] == "FY2023 Total FY2024"


def test_merge_headers_trailing_blank_without_other_row_token_stays_empty() -> None:
    """A lone trailing blank is ambiguous: no period is invented for it."""
    merged = pdf_processor._merge_headers([["", "FY2023", ""]])
    assert merged[1] == "FY2023"
    assert merged[2] == ""


def test_merge_headers_trailing_blank_with_other_row_token_carries() -> None:
    """A trailing blank continues a multi-row merged header when another
    row labels the same column."""
    merged = pdf_processor._merge_headers(
        [["", "FY2023", ""], ["", "Standalone", "Consolidated"]]
    )
    assert merged[2] == "FY2023 Consolidated"


def test_serialize_table_ragged_row_is_data_not_header() -> None:
    """End-to-end: the ragged 'extra' cell stays a bare data value."""
    rows = [["Item", "FY2023"], ["Revenue", "120", "extra"]]

    result = serialize_table(rows)

    assert "Columns: Item | FY2023" in result
    assert "Revenue -> FY2023: 120 | extra" in result
    assert "Item Revenue" not in result


def test_serialize_table_interior_blank_still_carries_forward() -> None:
    """Interior blanks (between two tokens) keep legacy carry-forward."""
    rows = [
        ["", "FY2023", "", "FY2024", ""],
        ["", "Standalone", "Consolidated", "Standalone", "Consolidated"],
        ["Revenue", "100", "200", "300", "400"],
    ]

    result = serialize_table(rows)

    assert "FY2023 Consolidated: 200" in result
    assert "FY2024 Consolidated: 400" in result


# ---------------------------------------------------------------------------
# Regression tests: single-token headers vs section labels (C1 fix)
# ---------------------------------------------------------------------------


def test_split_header_rows_single_token_period_is_header() -> None:
    """A lone 'FY2023' row is a header, not a section label."""
    rows = [
        ["", "FY2023", ""],
        ["Revenue", "100", "200"],
    ]

    header_rows, data_rows, header_pos = pdf_processor._split_header_rows(rows)

    assert header_pos == [0]
    assert header_rows == [["", "FY2023", ""]]
    assert data_rows == [["Revenue", "100", "200"]]


def test_split_header_rows_single_token_scope_is_header() -> None:
    """A lone 'Standalone' row is a header, not a section label."""
    rows = [
        ["", "Standalone", ""],
        ["Revenue", "100", "200"],
    ]

    header_rows, data_rows, header_pos = pdf_processor._split_header_rows(rows)

    assert header_pos == [0]
    assert header_rows == [["", "Standalone", ""]]
    assert data_rows == [["Revenue", "100", "200"]]


def test_serialize_table_single_token_period_header_followed_by_data() -> None:
    """End-to-end: lone period header labels the data; trailing blank stays empty."""
    rows = [
        ["", "FY2023", ""],
        ["Revenue", "100", "200"],
    ]

    result = serialize_table(rows)

    assert "Columns: FY2023" in result
    assert "Revenue -> FY2023: 100 | 200" in result
    assert "Revenue" not in result.split("\n", 1)[0]


def test_serialize_table_single_token_scope_header_followed_by_data() -> None:
    """End-to-end: lone scope header labels the data."""
    rows = [
        ["", "Standalone", ""],
        ["Revenue", "100", "200"],
    ]

    result = serialize_table(rows)

    assert "Columns: Standalone" in result
    assert "Revenue -> Standalone: 100 | 200" in result


def test_split_header_rows_label_then_single_token_period_header() -> None:
    """'ASSETS' stays data while a following lone 'FY2023' becomes the header."""
    rows = [
        ["ASSETS", "", ""],
        ["", "FY2023", ""],
        ["Cash", "10", "20"],
    ]

    header_rows, data_rows, header_pos = pdf_processor._split_header_rows(rows)

    assert header_pos == [1]
    assert header_rows == [["", "FY2023", ""]]
    assert data_rows == [["ASSETS", "", ""], ["Cash", "10", "20"]]


def test_serialize_table_label_then_single_token_period_header() -> None:
    """End-to-end: label preserved as content, lone period still headers."""
    rows = [
        ["ASSETS", "", ""],
        ["", "FY2023", ""],
        ["Cash", "10", "20"],
    ]

    result = serialize_table(rows)

    assert "Columns: FY2023" in result
    assert "ASSETS" in result
    assert "Cash -> FY2023: 10 | 20" in result


def test_serialize_table_label_with_no_header_preserves_content() -> None:
    """A section label followed by obvious numeric data invents no header."""
    rows = [
        ["ASSETS", "", ""],
        ["Cash", "10", "20"],
    ]

    header_rows, data_rows, header_pos = pdf_processor._split_header_rows(rows)

    assert header_rows == []
    assert header_pos == []
    assert data_rows == rows

    result = serialize_table(rows)

    # No invented column keys; label and values are preserved as content.
    assert "Columns:" not in result
    assert "ASSETS" in result
    assert "Cash -> 10 | 20" in result
    assert "FY2023" not in result


def test_serialize_table_sparse_data_row_not_treated_as_label() -> None:
    """A sparse row after the header block stays data, not a skipped label."""
    rows = [
        ["Item", "FY2023"],
        ["", "999"],
    ]

    result = serialize_table(rows)

    assert "FY2023: 999" in result
    assert "999" in result


def test_split_header_rows_ambiguous_blank_header_unchanged() -> None:
    """The ambiguous single-period header + data case still resolves."""
    rows = [
        ["", "FY2023", ""],
        ["Revenue", "100", "200"],
    ]

    result = serialize_table(rows)

    assert "Revenue -> FY2023: 100 | 200" in result
    assert "FY2023: 200" not in result
