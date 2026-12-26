"""
utils.py
--------
Shared utility functions for the Financial Document Intelligence System.

This module provides three independent, stateless helpers used across
the rest of the application:

  calculate_file_hash   — SHA-256 digest of a file, read in chunks.
  validate_pdf_filename — sanitises and validates a bare PDF filename.
  ensure_directory      — creates a directory (and parents) if absent.

None of these functions import from other src modules, so they can be
used freely by any module in the package without introducing circular
dependencies.  File contents are never logged.
"""

import hashlib
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

# Chunk size used when reading files for hashing (64 KiB).
# Large enough to minimise syscall overhead; small enough to keep
# memory usage flat regardless of file size.
_HASH_CHUNK_SIZE: int = 65536


# ---------------------------------------------------------------------------
# calculate_file_hash
# ---------------------------------------------------------------------------

def calculate_file_hash(file_path: Union[str, Path]) -> str:
    """
    Calculate the SHA-256 hexadecimal digest of a file.

    The file is read in fixed-size chunks so that arbitrarily large PDF
    files do not need to be loaded into memory all at once.  The returned
    digest is lowercase hex, exactly 64 characters, and is directly
    compatible with the SHA-256 validation performed by VectorStore.

    Parameters
    ----------
    file_path : str or Path
        Path to the file to hash.  May be relative or absolute; it is
        resolved to an absolute path before any checks are performed.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest (64 characters).

    Raises
    ------
    TypeError
        If file_path is not a str or Path.
    FileNotFoundError
        If the resolved path does not exist.
    ValueError
        If the resolved path exists but is not a regular file (e.g. it
        is a directory or a special device file).
    OSError
        If the file cannot be opened or read (e.g. permission denied).
    """
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"file_path must be a str or Path, got {type(file_path).__name__}."
        )

    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(
            f"Path exists but is not a regular file: {path}"
        )

    hasher = hashlib.sha256()

    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_HASH_CHUNK_SIZE), b""):
                hasher.update(chunk)
    except OSError as exc:
        raise OSError(
            f"Could not read file for hashing '{path.name}': {exc}"
        ) from exc

    digest = hasher.hexdigest()  # always lowercase hex

    logger.debug("Successfully calculated SHA-256 for '%s'.", path.name)

    return digest


# ---------------------------------------------------------------------------
# validate_pdf_filename
# ---------------------------------------------------------------------------

def validate_pdf_filename(filename: str) -> str:
    """
    Validate and return a safe bare PDF filename.

    This function is intentionally strict: it accepts only a plain
    filename (no directory components) with a `.pdf` extension.  It is
    designed to guard against directory-traversal attacks when filenames
    originate from user-supplied upload data.

    Validation rules (applied in order):
      1. Must be a str.
      2. Must not be empty or whitespace-only after stripping.
      3. Must not contain OS path separators (``/`` or ``\\``).
      4. Must not contain the ``..`` parent-directory sequence.
      5. ``Path(filename).name`` must equal the stripped filename,
         confirming there are no embedded directory components.
      6. Must have a ``.pdf`` extension (case-insensitive).

    Parameters
    ----------
    filename : str
        The filename to validate.  Should be a bare name such as
        ``"annual_report_2023.pdf"``, not a full or relative path.

    Returns
    -------
    str
        The stripped filename, unchanged aside from leading/trailing
        whitespace removal, if all checks pass.

    Raises
    ------
    TypeError
        If filename is not a str.
    ValueError
        If any validation rule is violated, with a message identifying
        which rule failed.
    """
    if not isinstance(filename, str):
        raise TypeError(
            f"filename must be a str, got {type(filename).__name__}."
        )

    stripped = filename.strip()

    if not stripped:
        raise ValueError(
            "filename must not be empty or whitespace-only."
        )

    # Reject explicit path separators.
    if "/" in stripped or "\\" in stripped:
        raise ValueError(
            f"filename must not contain path separators: '{stripped}'"
        )

    # Reject the parent-directory sequence anywhere in the name.
    if ".." in stripped:
        raise ValueError(
            f"filename must not contain directory traversal sequences: "
            f"'{stripped}'"
        )

    # Path.name strips all directory components; if it differs from the
    # input, the input contained implicit directory structure.
    if Path(stripped).name != stripped:
        raise ValueError(
            f"filename must be a bare filename with no directory components: "
            f"'{stripped}'"
        )

    # Extension check — case-insensitive so "Report.PDF" is also accepted.
    if Path(stripped).suffix.lower() != ".pdf":
        raise ValueError(
            f"filename must have a .pdf extension, got: '{stripped}'"
        )

    logger.debug("Validated PDF filename: '%s'", stripped)

    return stripped


# ---------------------------------------------------------------------------
# ensure_directory
# ---------------------------------------------------------------------------

def ensure_directory(directory: Union[str, Path]) -> Path:
    """
    Create a directory and all missing parent directories if absent.

    Calling this function when the directory already exists is safe and
    has no effect.  It is the intended way to materialise the
    ``UPLOAD_DIR`` and ``VECTOR_STORE_DIR`` paths defined in
    ``src.config`` before any file is written to them.

    Parameters
    ----------
    directory : str or Path
        The directory path to create.  May be relative or absolute.

    Returns
    -------
    Path
        The resolved absolute ``Path`` object for the directory.

    Raises
    ------
    TypeError
        If directory is not a str or Path.
    RuntimeError
        If the path already exists but is not a directory (e.g. a file
        with the same name exists), or if directory creation fails for
        any other OS-level reason.
    """
    if not isinstance(directory, (str, Path)):
        raise TypeError(
            f"directory must be a str or Path, "
            f"got {type(directory).__name__}."
        )

    path = Path(directory).resolve()

    # If the path already exists as a non-directory, fail early with a
    # clear message rather than letting mkdir raise a cryptic OSError.
    if path.exists() and not path.is_dir():
        raise RuntimeError(
            f"Cannot create directory '{path}': a file with that name "
            "already exists."
        )

    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Failed to create directory '{path}': {exc}"
        ) from exc

    logger.debug("Directory ready: '%s'", path)

    return path
