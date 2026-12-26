"""
app.py
------
Streamlit user interface for the Financial Document Intelligence System.

Users can upload one or more financial PDF documents, which are validated,
deduplicated via SHA-256 hashes, extracted page by page, chunked, embedded,
and persisted in a FAISS vector store. Users can then ask natural-language
questions and receive answers grounded strictly in the indexed documents,
accompanied by PDF filename and 1-indexed page citations.

Ingestion pipeline (per new PDF)
--------------------------------
  utils.validate_pdf_filename()        — reject unsafe or non-PDF names
  utils.ensure_directory()             — prepare data/uploads/ & store dir
  utils.calculate_file_hash()          — compute SHA-256 digest on disk
  pdf_processor.extract_pdf_text()     — extract pages with source/page metadata
  text_processor.split_documents()     — split pages into overlapping chunks
  vector_store.VectorStore.add_documents() — embed and index atomically
  vector_store.VectorStore.save()      — persist index, metadata, and manifest

Question-answering pipeline
---------------------------
  qa_chain.QAChain.answer()            — retrieve top-k chunks, query Groq, cite
"""

import hashlib
import html
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    TOP_K,
    UPLOAD_DIR,
    VECTOR_STORE_DIR,
)
from src.pdf_processor import extract_pdf_text
from src.qa_chain import FALLBACK_PHRASE, QAChain
from src.text_processor import split_documents
from src.utils import (
    calculate_file_hash,
    ensure_directory,
    validate_pdf_filename,
)
from src.vector_store import (
    INDEX_PATH,
    MANIFEST_PATH,
    METADATA_PATH,
    VectorStore,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Regex helpers for safe Markdown display of financial text containing "$".
_CODE_SEGMENT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]*`)")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _is_groq_api_key_configured() -> bool:
    """Return True if a non-empty Groq API key is configured."""
    return isinstance(GROQ_API_KEY, str) and bool(GROQ_API_KEY.strip())


def _escape_markdown_dollars(text: str) -> str:
    """Escape bare '$' outside code spans so currency is not parsed as LaTeX."""
    segments = _CODE_SEGMENT_RE.split(text)
    for idx in range(0, len(segments), 2):
        segments[idx] = _UNESCAPED_DOLLAR_RE.sub(r"\\$", segments[idx])
    return "".join(segments)


def _format_excerpt_html(excerpt: str) -> str:
    """Render a verbatim PDF excerpt safely with line wrapping in both themes."""
    safe_excerpt = html.escape(excerpt).replace("$", "&#36;")
    return (
        '<div style="'
        "border-left: 3px solid rgba(128, 128, 128, 0.45); "
        "padding: 0.55rem 0.9rem; "
        "white-space: pre-wrap; "
        "overflow-wrap: anywhere; "
        "font-size: 0.92rem; "
        "line-height: 1.5; "
        'margin: 0.25rem 0;">'
        f"{safe_excerpt}"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Session-state management
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    """Initialise persistent Streamlit session state safely."""
    if "vector_store" not in st.session_state:
        vs = VectorStore()
        load_error: Optional[str] = None
        try:
            vs.load()
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            load_error = str(exc)
            logger.error("Failed to load persisted vector store: %s", exc)
        st.session_state["vector_store"] = vs
        st.session_state["load_error"] = load_error

    if "qa_chain" not in st.session_state:
        st.session_state["qa_chain"] = QAChain(st.session_state["vector_store"])

    if "load_error" not in st.session_state:
        st.session_state["load_error"] = None

    # Maps active uploader item tokens -> outcome dicts so Streamlit reruns
    # never re-process valid, duplicate, or invalid uploads repeatedly.
    if "upload_outcomes" not in st.session_state:
        st.session_state["upload_outcomes"] = {}

    # Stores completed Q&A turns so answers and citations persist across reruns.
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []

    # Tracks which document (by SHA-256 hash) is awaiting delete confirmation.
    if "pending_delete_hash" not in st.session_state:
        st.session_state["pending_delete_hash"] = None

    # Holds the result of the most recent deletion attempt for one-time display.
    if "delete_feedback" not in st.session_state:
        st.session_state["delete_feedback"] = None


def _clear_qa_history() -> None:
    """Reset the displayed Q&A history without affecting indexed documents."""
    st.session_state["qa_history"] = []


# ---------------------------------------------------------------------------
# Upload safety & ingestion helpers
# ---------------------------------------------------------------------------

def _get_upload_token(uploaded_file) -> str:
    """Build a stable per-upload identifier to avoid reprocessing on reruns."""
    file_id = getattr(uploaded_file, "file_id", None)
    file_size = getattr(uploaded_file, "size", 0)
    if file_id:
        return f"{file_id}:{uploaded_file.name}:{file_size}"
    raw_bytes = bytes(uploaded_file.getvalue())
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return f"{uploaded_file.name}:{file_size}:{digest}"


def _cleanup_created_paths(
    saved_path: Optional[Path],
    created_file: bool,
    created_dirs: list[Path],
) -> None:
    """Remove a newly written invalid file and any empty collision folders."""
    if created_file and saved_path is not None:
        try:
            saved_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "Could not remove failed upload '%s': %s",
                saved_path.name,
                exc,
            )

    for directory in reversed(created_dirs):
        try:
            directory.rmdir()
        except OSError:
            # Directory may not be empty or may already be gone.
            pass


def _ensure_within_directory(target_path: Path, root_dir: Path, label: str) -> Path:
    """Resolve target_path and confirm it stays strictly inside root_dir."""
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(root_dir)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to write outside the uploads directory: '{label}'."
        ) from exc
    return resolved_target


def _save_uploaded_pdf(
    safe_name: str,
    file_bytes: bytes,
    expected_hash: str,
) -> tuple[Path, bool, list[Path]]:
    """
    Atomically save uploaded PDF bytes inside UPLOAD_DIR without overwriting
    a different file that shares the same filename.

    Returns
    -------
    tuple[Path, bool, list[Path]]
        (saved_path, created_file, created_dirs)
    """
    upload_root = ensure_directory(UPLOAD_DIR)
    target_dir = upload_root
    created_dirs: list[Path] = []

    candidate_path = _ensure_within_directory(
        upload_root / safe_name, upload_root, safe_name
    )

    if candidate_path.exists():
        if not candidate_path.is_file():
            raise RuntimeError(
                f"Cannot save '{safe_name}': a non-file entry exists at that path."
            )
        if calculate_file_hash(candidate_path) == expected_hash:
            return candidate_path, False, created_dirs

        # Different content shares this filename: isolate inside a hash-named
        # subdirectory under data/uploads/ so extract_pdf_text() still sees the
        # bare original filename for source citations.
        for prefix in (expected_hash[:12], expected_hash):
            collision_dir = _ensure_within_directory(
                upload_root / prefix, upload_root, safe_name
            )
            dir_existed = collision_dir.exists()
            try:
                target_dir = ensure_directory(collision_dir)
            except RuntimeError:
                _cleanup_created_paths(None, False, created_dirs)
                raise
            if not dir_existed:
                created_dirs.append(target_dir)

            candidate_path = _ensure_within_directory(
                target_dir / safe_name, upload_root, safe_name
            )
            if not candidate_path.exists():
                break
            if not candidate_path.is_file():
                _cleanup_created_paths(None, False, created_dirs)
                raise RuntimeError(
                    f"Cannot save '{safe_name}': a non-file entry exists at that path."
                )
            if calculate_file_hash(candidate_path) == expected_hash:
                return candidate_path, False, created_dirs
        else:
            _cleanup_created_paths(None, False, created_dirs)
            raise RuntimeError(
                f"Could not find a collision-free path for '{safe_name}'."
            )

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_dir,
            suffix=".pdf.tmp",
            delete=False,
        ) as tmp:
            temp_path = Path(tmp.name)
            tmp.write(file_bytes)
            tmp.flush()
            os.fsync(tmp.fileno())

        os.replace(temp_path, candidate_path)
        temp_path = None
    except OSError as exc:
        _cleanup_created_paths(None, False, created_dirs)
        raise OSError(f"Could not save '{safe_name}': {exc}") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return candidate_path, True, created_dirs


def _process_uploaded_file(uploaded_file) -> dict:
    """
    Validate, deduplicate, save, extract, split, index, and persist one PDF.

    Returns an outcome dict with keys: "status", "filename", "message".
    """
    raw_name = getattr(uploaded_file, "name", "")
    display_name = str(raw_name) if raw_name else "uploaded_file"

    # 1. Validate filename before touching the filesystem.
    try:
        safe_name = validate_pdf_filename(raw_name)
    except (TypeError, ValueError) as exc:
        return {
            "status": "error",
            "filename": display_name,
            "message": str(exc),
        }

    # 2. Read bytes and reject empty files.
    try:
        file_bytes = bytes(uploaded_file.getvalue())
    except Exception as exc:
        return {
            "status": "error",
            "filename": safe_name,
            "message": f"Could not read uploaded file data: {exc}",
        }

    if not file_bytes:
        return {
            "status": "error",
            "filename": safe_name,
            "message": "The uploaded file is empty.",
        }

    # 3. Fast in-memory SHA-256 duplicate check before writing to disk.
    raw_hash = hashlib.sha256(file_bytes).hexdigest()
    vs: VectorStore = st.session_state["vector_store"]
    if raw_hash in vs.file_hashes:
        return {
            "status": "duplicate",
            "filename": safe_name,
            "message": "Already indexed (matching SHA-256 hash) — skipped.",
        }

    # 4. Save safely inside data/uploads/.
    try:
        saved_path, created_file, created_dirs = _save_uploaded_pdf(
            safe_name, file_bytes, raw_hash
        )
    except (TypeError, ValueError, RuntimeError, OSError) as exc:
        return {
            "status": "error",
            "filename": safe_name,
            "message": str(exc),
        }

    # 5. Verify on-disk hash, extract text, split chunks, and add to FAISS.
    try:
        file_hash = calculate_file_hash(saved_path)
        if file_hash != raw_hash:
            raise RuntimeError(
                "Saved file integrity check failed (SHA-256 mismatch)."
            )

        if file_hash in vs.file_hashes:
            _cleanup_created_paths(saved_path, created_file, created_dirs)
            return {
                "status": "duplicate",
                "filename": safe_name,
                "message": "Already indexed (matching SHA-256 hash) — skipped.",
            }

        pages = extract_pdf_text(saved_path)
        chunks = split_documents(pages)
        vs.add_documents(chunks, file_hash)
    except (FileNotFoundError, TypeError, ValueError, RuntimeError, OSError) as exc:
        _cleanup_created_paths(saved_path, created_file, created_dirs)
        return {
            "status": "error",
            "filename": safe_name,
            "message": str(exc),
        }
    except Exception as exc:
        _cleanup_created_paths(saved_path, created_file, created_dirs)
        logger.error(
            "Unexpected error while processing '%s': %s",
            safe_name,
            type(exc).__name__,
        )
        return {
            "status": "error",
            "filename": safe_name,
            "message": (
                "An unexpected error occurred while processing this file "
                f"({type(exc).__name__}). Please verify the PDF and try again."
            ),
        }

    # 6. Persist FAISS index, metadata, and manifest.
    try:
        ensure_directory(VECTOR_STORE_DIR)
        vs.save()
    except (ValueError, RuntimeError, OSError) as exc:
        logger.warning(
            "Indexed '%s' in memory but failed to save vector store: %s",
            safe_name,
            exc,
        )
        return {
            "status": "warning",
            "filename": safe_name,
            "message": (
                f"Indexed {len(pages)} page(s) ({len(chunks)} chunk(s)) for "
                f"this session, but could not save to disk: {exc}"
            ),
        }

    logger.info(
        "Indexed '%s' (%d page(s), %d chunk(s)).",
        safe_name,
        len(pages),
        len(chunks),
    )
    return {
        "status": "success",
        "filename": safe_name,
        "message": f"Indexed {len(pages)} page(s) into {len(chunks)} chunk(s).",
    }


def _get_indexed_file_summary(vs: VectorStore) -> list[dict]:
    """Build per-document page, chunk, and hash info from persisted metadata."""
    grouped: dict[tuple[str, str], dict] = {}
    for file_hash, doc in zip(vs.document_hashes, vs.documents):
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        key = (file_hash, source)
        entry = grouped.setdefault(
            key,
            {"file_hash": file_hash, "source": source, "pages": set(), "chunks": 0},
        )
        if isinstance(page, int) and not isinstance(page, bool) and page >= 1:
            entry["pages"].add(page)
        entry["chunks"] += 1

    summary = [
        {
            "file_hash": item["file_hash"],
            "source": item["source"],
            "pages": len(item["pages"]),
            "chunks": item["chunks"],
        }
        for item in grouped.values()
    ]
    summary.sort(key=lambda item: item["source"].lower())
    return summary


# ---------------------------------------------------------------------------
# Document deletion
# ---------------------------------------------------------------------------

def _persist_store_after_removal(vs: VectorStore) -> None:
    """
    Persist the vector store after a deletion.

    If no chunks remain, the three persistence files are removed so that a
    future load() starts from a clean, empty store (an empty store cannot be
    serialised by save(), which requires at least one vector).
    """
    if vs.index is None or vs.index.ntotal == 0:
        for path in (INDEX_PATH, METADATA_PATH, MANIFEST_PATH):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise RuntimeError(
                    f"Could not remove persisted store file '{path.name}': {exc}"
                ) from exc
        return

    vs.save()


def _delete_indexed_document(vs: VectorStore, file_hash: str, source: str) -> dict:
    """
    Remove one indexed PDF (and all its chunks) and persist the change.

    Returns an outcome dict with keys: "status", "filename", "message".
    On any failure the previous in-memory state is restored so the session
    store stays consistent with the store on disk.
    """
    snapshot = (vs.index, vs.documents, vs.document_hashes, vs.file_hashes)
    try:
        removed = vs.remove_document(file_hash)
        _persist_store_after_removal(vs)
    except (TypeError, ValueError, RuntimeError, OSError) as exc:
        vs.index, vs.documents, vs.document_hashes, vs.file_hashes = snapshot
        logger.warning("Failed to delete '%s': %s", source, exc)
        return {
            "status": "error",
            "filename": source,
            "message": f"Could not delete this document: {exc}",
        }
    except Exception as exc:
        vs.index, vs.documents, vs.document_hashes, vs.file_hashes = snapshot
        logger.error(
            "Unexpected error while deleting '%s': %s", source, type(exc).__name__
        )
        return {
            "status": "error",
            "filename": source,
            "message": (
                "An unexpected error occurred while deleting this document "
                f"({type(exc).__name__}). The document was not removed."
            ),
        }

    logger.info("Deleted '%s' (%d chunk(s)).", source, removed)
    return {
        "status": "success",
        "filename": source,
        "message": f"Deleted document and {removed} chunk(s).",
    }


def _request_delete_document(file_hash: str) -> None:
    """Callback: mark a document as awaiting delete confirmation."""
    st.session_state["pending_delete_hash"] = file_hash
    st.session_state["delete_feedback"] = None


def _cancel_delete_document() -> None:
    """Callback: cancel a pending document deletion."""
    st.session_state["pending_delete_hash"] = None


def _confirm_delete_document(file_hash: str, source: str) -> None:
    """Callback: perform a confirmed deletion and record the outcome."""
    vs: VectorStore = st.session_state["vector_store"]
    st.session_state["delete_feedback"] = _delete_indexed_document(vs, file_hash, source)
    st.session_state["pending_delete_hash"] = None


# ---------------------------------------------------------------------------
# Sidebar UI
# ---------------------------------------------------------------------------

def _render_upload_outcome(outcome: dict) -> None:
    """Display one cached upload status notice in the sidebar."""
    name = _escape_markdown_dollars(outcome["filename"])
    message = _escape_markdown_dollars(outcome["message"])
    status = outcome["status"]

    if status == "success":
        st.sidebar.success(f"**{name}**: {message}")
    elif status == "duplicate":
        st.sidebar.info(f"**{name}**: {message}")
    elif status == "warning":
        st.sidebar.warning(f"**{name}**: {message}")
    else:
        st.sidebar.error(f"**{name}**: {message}")


def _render_sidebar(api_key_configured: bool) -> None:
    """Render document upload controls, status notices, and index metadata."""
    st.sidebar.title("Document Library")
    st.sidebar.caption(
        "Upload text-based financial PDFs. Duplicate files are detected "
        "automatically using SHA-256 hashes."
    )

    if api_key_configured:
        st.sidebar.success("Groq API key: Configured")
    else:
        st.sidebar.warning(
            "Groq API key not set. Document upload and indexing still work; "
            "add `GROQ_API_KEY` to `.env` and restart to enable Q&A."
        )

    load_error = st.session_state.get("load_error")
    if load_error:
        st.sidebar.error(
            f"Could not load saved vector store: "
            f"{_escape_markdown_dollars(load_error)}"
        )

    st.sidebar.divider()
    st.sidebar.subheader("Upload PDFs")

    uploaded_files = st.sidebar.file_uploader(
        label="Select one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=(
            "Annual reports, 10-K/10-Q filings, financial statements, or "
            "other text-based PDF documents."
        ),
    )

    upload_outcomes: dict[str, dict] = st.session_state["upload_outcomes"]

    if uploaded_files:
        active_entries: list[tuple[str, object]] = [
            (_get_upload_token(uf), uf) for uf in uploaded_files
        ]
        active_tokens = {token for token, _ in active_entries}

        # Prune outcomes for files the user removed from the uploader widget.
        stale_tokens = [
            token for token in upload_outcomes if token not in active_tokens
        ]
        for token in stale_tokens:
            del upload_outcomes[token]

        pending = [
            (token, uf)
            for token, uf in active_entries
            if token not in upload_outcomes
        ]

        if pending:
            counts = {"success": 0, "duplicate": 0, "warning": 0, "error": 0}
            with st.sidebar.status(
                f"Processing {len(pending)} file(s)…", expanded=True
            ) as status:
                for token, uf in pending:
                    name = _escape_markdown_dollars(str(getattr(uf, "name", "PDF")))
                    st.write(f"Processing **{name}**…")
                    outcome = _process_uploaded_file(uf)
                    upload_outcomes[token] = outcome
                    counts[outcome["status"]] += 1

                parts = []
                if counts["success"]:
                    parts.append(f"{counts['success']} indexed")
                if counts["duplicate"]:
                    parts.append(f"{counts['duplicate']} duplicate")
                if counts["warning"]:
                    parts.append(f"{counts['warning']} warning")
                if counts["error"]:
                    parts.append(f"{counts['error']} failed")
                summary_text = ", ".join(parts) if parts else "done"

                status.update(
                    label=f"Finished processing {len(pending)} file(s): {summary_text}.",
                    state="error" if counts["error"] else "complete",
                    expanded=False,
                )

        for token, _ in active_entries:
            _render_upload_outcome(upload_outcomes[token])
    else:
        upload_outcomes.clear()

    # --- Index overview ---------------------------------------------------
    vs: VectorStore = st.session_state["vector_store"]
    st.sidebar.divider()
    st.sidebar.subheader("Indexed Documents")

    chunk_count = vs.index.ntotal if vs.index is not None else 0
    file_count = len(vs.file_hashes)

    col_files, col_chunks = st.sidebar.columns(2)
    col_files.metric("Documents", file_count)
    col_chunks.metric("Chunks", chunk_count)

    if chunk_count == 0:
        st.sidebar.caption("No documents indexed yet.")
    else:
        pending_delete = st.session_state.get("pending_delete_hash")
        for item in _get_indexed_file_summary(vs):
            file_hash = item["file_hash"]
            source = item["source"]
            safe_source = html.escape(source).replace("$", "&#36;")
            pages = item["pages"]
            chunks = item["chunks"]
            page_label = "page" if pages == 1 else "pages"
            chunk_label = "chunk" if chunks == 1 else "chunks"
            st.sidebar.markdown(
                f'<div style="margin-bottom: 0.25rem;">'
                f"<strong>{safe_source}</strong><br/>"
                f'<span style="opacity: 0.75; font-size: 0.85rem;">'
                f"{pages} {page_label} · {chunks} {chunk_label}"
                f"</span></div>",
                unsafe_allow_html=True,
            )

            if pending_delete == file_hash:
                st.sidebar.warning(
                    f"Delete {_escape_markdown_dollars(source)} and all of its "
                    "chunks? This cannot be undone."
                )
                confirm_col, cancel_col = st.sidebar.columns(2)
                confirm_col.button(
                    "Confirm delete",
                    key=f"confirm_delete_{file_hash}",
                    type="primary",
                    on_click=_confirm_delete_document,
                    args=(file_hash, source),
                )
                cancel_col.button(
                    "Cancel",
                    key=f"cancel_delete_{file_hash}",
                    on_click=_cancel_delete_document,
                )
            else:
                st.sidebar.button(
                    "Delete",
                    key=f"request_delete_{file_hash}",
                    on_click=_request_delete_document,
                    args=(file_hash,),
                )

    feedback = st.session_state.get("delete_feedback")
    if feedback:
        st.session_state["delete_feedback"] = None
        name = _escape_markdown_dollars(feedback["filename"])
        message = _escape_markdown_dollars(feedback["message"])
        if feedback["status"] == "success":
            st.sidebar.success(f"**{name}**: {message}")
        else:
            st.sidebar.error(f"**{name}**: {message}")

    # --- Non-sensitive pipeline settings ----------------------------------
    with st.sidebar.expander("System Configuration", expanded=False):
        st.markdown(
            f"- **Embedding model:** `{EMBEDDING_MODEL}`\n"
            f"- **Vector store:** `FAISS (IndexFlatL2)`\n"
            f"- **LLM model:** `{GROQ_MODEL}`\n"
            f"- **Chunk size / overlap:** `{CHUNK_SIZE}` / `{CHUNK_OVERLAP}`\n"
            f"- **Top-k retrieval:** `{TOP_K}`"
        )


# ---------------------------------------------------------------------------
# Main panel UI
# ---------------------------------------------------------------------------

def _render_sources(sources: list[dict], expand_first: bool = False) -> None:
    """Render grounded citation entries with filename, page, and excerpt."""
    if not sources:
        return

    st.markdown("**Sources**")
    for idx, src in enumerate(sources, start=1):
        source_name = _escape_markdown_dollars(str(src.get("source", "unknown")))
        page_num = src.get("page", "?")
        excerpt = str(src.get("excerpt", ""))
        label = f"[{idx}] {source_name} — Page {page_num}"
        with st.expander(label, expanded=(expand_first and idx == 1)):
            st.markdown(_format_excerpt_html(excerpt), unsafe_allow_html=True)


def _render_qa_entry(entry: dict, is_latest: bool = False) -> None:
    """Render one Q&A entry (question, answer or fallback/error, citations)."""
    if is_latest:
        st.subheader("Answer")
        st.markdown(f"**Question:** {_escape_markdown_dollars(entry['question'])}")

    if entry.get("error"):
        st.error(_escape_markdown_dollars(entry["error"]))
        return

    if entry.get("is_fallback"):
        st.warning(FALLBACK_PHRASE)
        return

    st.markdown(_escape_markdown_dollars(entry["answer"]))
    _render_sources(entry.get("sources", []), expand_first=is_latest)


def _render_main(api_key_configured: bool) -> None:
    """Render the page header, question form, answer panel, and history."""
    st.title("Financial Document Intelligence System")
    st.markdown(
        "Ask questions about your uploaded financial PDF documents and receive "
        "grounded answers backed by filename and page citations."
    )
    st.divider()

    if not api_key_configured:
        st.warning(
            "**Groq API key is missing.** You can still upload, validate, and "
            "index PDF documents using the sidebar. To enable question "
            "answering, add `GROQ_API_KEY` to your `.env` file and restart "
            "the application."
        )

    vs: VectorStore = st.session_state["vector_store"]
    store_is_empty = vs.index is None or vs.index.ntotal == 0

    if store_is_empty:
        st.info(
            "Upload one or more text-based financial PDFs in the sidebar to "
            "get started.\n\n"
            "1. **Upload PDFs** — files are validated and saved safely inside `data/uploads/`.\n"
            "2. **Index & Persist** — text is extracted, split, embedded locally, and saved to FAISS.\n"
            "3. **Ask Questions** — get grounded answers with source filename and page citations."
        )

    inputs_disabled = store_is_empty or not api_key_configured

    with st.form(key="qa_form", clear_on_submit=False):
        question = st.text_area(
            label="Ask a question about your indexed documents",
            placeholder=(
                "e.g., What was the total revenue reported for fiscal year 2023? "
                "What key risk factors were disclosed?"
            ),
            height=100,
            disabled=inputs_disabled,
            help=(
                "Upload at least one PDF document first."
                if store_is_empty
                else (
                    "Configure GROQ_API_KEY in .env to enable questions."
                    if not api_key_configured
                    else "Answers are generated strictly from indexed documents."
                )
            ),
        )
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            submitted = st.form_submit_button(
                label="Ask Question",
                type="primary",
                disabled=inputs_disabled,
            )

    if submitted:
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            st.warning("Please enter a question before submitting.")
        elif not api_key_configured:
            st.error(
                "GROQ_API_KEY is not configured. Add it to your .env file and "
                "restart the application to ask questions."
            )
        else:
            qa: QAChain = st.session_state["qa_chain"]
            with st.spinner("Searching documents and generating grounded answer…"):
                try:
                    result = qa.answer(cleaned_question)
                    entry = {
                        "question": cleaned_question,
                        "answer": result["answer"],
                        "sources": result["sources"],
                        "is_fallback": result["is_fallback"],
                        "error": None,
                    }
                except (TypeError, ValueError, RuntimeError) as exc:
                    entry = {
                        "question": cleaned_question,
                        "answer": "",
                        "sources": [],
                        "is_fallback": False,
                        "error": f"Could not answer the question: {exc}",
                    }
                except Exception as exc:
                    logger.error(
                        "Unexpected error while answering question: %s",
                        type(exc).__name__,
                    )
                    entry = {
                        "question": cleaned_question,
                        "answer": "",
                        "sources": [],
                        "is_fallback": False,
                        "error": (
                            "An unexpected error occurred while generating "
                            f"the answer ({type(exc).__name__}). "
                            "Please try again."
                        ),
                    }
            st.session_state["qa_history"].append(entry)

    history: list[dict] = st.session_state["qa_history"]
    if history:
        st.divider()
        _render_qa_entry(history[-1], is_latest=True)

        if len(history) > 1:
            st.divider()
            st.subheader("Previous Questions")
            for prior in reversed(history[:-1]):
                raw_title = prior["question"]
                if len(raw_title) > 100:
                    raw_title = raw_title[:100].rstrip() + "…"
                title = _escape_markdown_dollars(raw_title)
                with st.expander(title, expanded=False):
                    _render_qa_entry(prior, is_latest=False)

        st.button(
            label="Clear Conversation History",
            on_click=_clear_qa_history,
        )

    st.divider()
    st.caption(
        "Answers are restricted to the indexed document content. Source "
        "filenames, page numbers, and excerpts are derived directly from "
        "PDF metadata."
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Financial Document Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()
    api_key_configured = _is_groq_api_key_configured()
    _render_sidebar(api_key_configured)
    _render_main(api_key_configured)


if __name__ == "__main__":
    main()
