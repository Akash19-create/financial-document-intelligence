"""
test_utils.py
-------------
Unit tests for the shared helper functions in ``src/utils.py``:

  calculate_file_hash   — SHA-256 digest of a file, read in fixed-size chunks.
  validate_pdf_filename — strict validation of a bare PDF filename.
  ensure_directory      — idempotent directory creation.

All filesystem tests use pytest's ``tmp_path`` fixture and none of them touch
the real upload directory or the persisted vector store.
"""

import hashlib
from pathlib import Path

import pytest

from src.utils import (
    calculate_file_hash,
    ensure_directory,
    validate_pdf_filename,
)

# Well-known SHA-256 digests used as independent, hard-coded expectations.
SHA256_HELLO_WORLD = (
    "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
)
SHA256_EMPTY = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)

# One byte larger than the module's internal 64 KiB read chunk, so the file
# spans multiple chunk reads and exercises the chunking boundary.
CHUNK_SIZE = 65536


# ---------------------------------------------------------------------------
# calculate_file_hash
# ---------------------------------------------------------------------------

class TestCalculateFileHash:
    def test_matches_known_sha256_for_known_content(self, tmp_path: Path) -> None:
        pdf = tmp_path / "hello.pdf"
        pdf.write_bytes(b"hello world")

        assert calculate_file_hash(pdf) == SHA256_HELLO_WORLD

    def test_returns_lowercase_hex_of_length_64(self, tmp_path: Path) -> None:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"some content")

        digest = calculate_file_hash(pdf)

        assert len(digest) == 64
        assert digest == digest.lower()
        int(digest, 16)  # must be valid hexadecimal

    def test_empty_file_uses_known_empty_digest(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.pdf"
        empty.write_bytes(b"")

        assert calculate_file_hash(empty) == SHA256_EMPTY

    def test_same_content_in_two_files_yields_same_digest(
        self, tmp_path: Path
    ) -> None:
        content = b"identical content"

        first = tmp_path / "first.pdf"
        second = tmp_path / "second.pdf"
        first.write_bytes(content)
        second.write_bytes(content)

        assert calculate_file_hash(first) == calculate_file_hash(second)

    def test_repeated_calls_on_same_file_are_stable(self, tmp_path: Path) -> None:
        pdf = tmp_path / "stable.pdf"
        pdf.write_bytes(b"stable content")

        assert calculate_file_hash(pdf) == calculate_file_hash(pdf)

    def test_accepts_str_and_path_and_agrees(self, tmp_path: Path) -> None:
        pdf = tmp_path / "both.pdf"
        pdf.write_bytes(b"hello world")

        assert calculate_file_hash(str(pdf)) == calculate_file_hash(pdf)

    def test_multi_chunk_file_matches_single_shot_hash(
        self, tmp_path: Path
    ) -> None:
        # Deterministic payload larger than one read chunk.
        payload = bytes(range(256)) * ((CHUNK_SIZE * 2) // 256 + 1)
        assert len(payload) > CHUNK_SIZE

        pdf = tmp_path / "large.pdf"
        pdf.write_bytes(payload)

        assert calculate_file_hash(pdf) == hashlib.sha256(payload).hexdigest()

    @pytest.mark.parametrize("bad_value", [123, None, b"bytes.pdf", ["list"]])
    def test_non_str_or_path_raises_type_error(self, bad_value: object) -> None:
        with pytest.raises(TypeError, match="must be a str or Path"):
            calculate_file_hash(bad_value)  # type: ignore[arg-type]

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="File not found"):
            calculate_file_hash(tmp_path / "does_not_exist.pdf")

    def test_directory_raises_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a regular file"):
            calculate_file_hash(tmp_path)

    def test_read_failure_is_wrapped_in_os_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf = tmp_path / "unreadable.pdf"
        pdf.write_bytes(b"unreadable content")

        def _raise_permission_error(self: Path, *args: object, **kwargs: object):
            raise PermissionError("simulated read failure")

        monkeypatch.setattr(Path, "open", _raise_permission_error)

        with pytest.raises(OSError, match="Could not read file for hashing"):
            calculate_file_hash(pdf)


# ---------------------------------------------------------------------------
# validate_pdf_filename
# ---------------------------------------------------------------------------

class TestValidatePdfFilename:
    @pytest.mark.parametrize(
        "filename",
        [
            "annual_report_2023.pdf",
            "REPORT.PDF",
            "Quarterly_Report.Pdf",
            "a.pdf",
            "with spaces.pdf",
        ],
    )
    def test_accepts_valid_pdf_filenames(self, filename: str) -> None:
        assert validate_pdf_filename(filename) == filename

    def test_strips_surrounding_whitespace(self) -> None:
        assert validate_pdf_filename("   report.pdf   ") == "report.pdf"

    def test_uppercase_extension_is_accepted(self) -> None:
        assert validate_pdf_filename("UPPER.PDF") == "UPPER.PDF"

    @pytest.mark.parametrize("filename", ["", "   ", "\t\n  "])
    def test_empty_or_whitespace_raises_value_error(self, filename: str) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            validate_pdf_filename(filename)

    @pytest.mark.parametrize(
        "filename",
        ["../x.pdf", "a/b.pdf", "a\\b.pdf", "sub/../x.pdf", "..\\x.pdf"],
    )
    def test_path_traversal_and_directory_paths_rejected(
        self, filename: str
    ) -> None:
        with pytest.raises(ValueError):
            validate_pdf_filename(filename)

    def test_parent_directory_sequence_without_separators_rejected(self) -> None:
        # Contains ".." but no path separators, isolating the traversal rule.
        with pytest.raises(ValueError, match="directory traversal"):
            validate_pdf_filename("report..pdf")

    @pytest.mark.parametrize(
        "filename",
        ["notes.txt", "data.csv", "report", "report.pdfx", "archive.pdf.zip"],
    )
    def test_non_pdf_extensions_rejected(self, filename: str) -> None:
        with pytest.raises(ValueError, match="must have a .pdf extension"):
            validate_pdf_filename(filename)

    @pytest.mark.parametrize("bad_value", [None, 123, b"report.pdf", Path("report.pdf")])
    def test_non_str_raises_type_error(self, bad_value: object) -> None:
        with pytest.raises(TypeError, match="must be a str"):
            validate_pdf_filename(bad_value)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ensure_directory
# ---------------------------------------------------------------------------

class TestEnsureDirectory:
    def test_creates_missing_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "new_dir"

        result = ensure_directory(target)

        assert result == target.resolve()
        assert result.is_dir()

    def test_creates_nested_parent_directories(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "c"

        result = ensure_directory(target)

        assert result.is_dir()
        assert (tmp_path / "a" / "b").is_dir()

    def test_calling_twice_is_safe_and_returns_same_path(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "repeat"

        first = ensure_directory(target)
        second = ensure_directory(target)

        assert first == second
        assert first.is_dir()

    def test_existing_directory_is_accepted(self, tmp_path: Path) -> None:
        target = tmp_path / "already_here"
        target.mkdir()

        result = ensure_directory(target)

        assert result == target.resolve()
        assert result.is_dir()

    def test_accepts_str(self, tmp_path: Path) -> None:
        target = tmp_path / "from_string"

        result = ensure_directory(str(target))

        assert result.is_dir()

    def test_existing_file_at_path_raises_runtime_error(self, tmp_path: Path) -> None:
        target = tmp_path / "conflict"
        target.write_text("I am a file")

        with pytest.raises(RuntimeError, match="a file with that name"):
            ensure_directory(target)

    @pytest.mark.parametrize("bad_value", [123, None, ["list"]])
    def test_non_str_or_path_raises_type_error(self, bad_value: object) -> None:
        with pytest.raises(TypeError, match="must be a str or Path"):
            ensure_directory(bad_value)  # type: ignore[arg-type]

    def test_mkdir_oserror_is_wrapped_in_runtime_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "cannot_create"

        def _raise_os_error(self: Path, *args: object, **kwargs: object):
            raise OSError("simulated mkdir failure")

        monkeypatch.setattr(Path, "mkdir", _raise_os_error)

        with pytest.raises(RuntimeError, match="Failed to create directory"):
            ensure_directory(target)
