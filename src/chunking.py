"""Section-aware chunking — an opt-in alternative to the stock character splitter.

`src/knowledge_base.py` is frozen by the assignment, so this module sits alongside it
rather than changing it, and *imports* its embedding model instead of duplicating the
model name. `build_section_knowledge_base()` has the same signature and return type as
`build_knowledge_base()`, so the two are interchangeable at the call site.

Why bother: every file in `data/` is a list of `ALLCAPS HEADER` + one prose paragraph.
A blind 500-character window cuts straight through that structure — it emits a 31-char
chunk containing only "GROWTH PACKAGE — $5,500/month" and puts the paragraph describing
that package in a *separate* chunk that never names it. This module keeps a section
whole and prefixes every chunk with its document title, so each vector is
self-identifying (which also stops the Acme Corp files bleeding into agency answers).

Run `python scripts/eval_retrieval.py` for the measured before/after.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.knowledge_base import get_embeddings

# Sized for flan-t5-base's 512-token input window, not for a general-purpose corpus:
# three chunks plus the prompt template have to fit. See `build_context` in pipeline.py.
TARGET_CHARS = 700
HARD_MAX_CHARS = 900
MIN_CHUNK_CHARS = 80

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_MAX_HEADER_CHARS = 100


def is_section_header(line: str) -> bool:
    """True for lines like `GROWTH PACKAGE — $5,500/month` or `HOW DOES ONBOARDING WORK?`.

    The corpus marks sections with an all-caps line. Requiring the *first few* letters to
    be uppercase (rather than the whole line) tolerates trailing lowercase in headers such
    as `ADD-ONS (available with any package)` and `STARTER PACKAGE — $2,500/month`, while
    rejecting body paragraphs that merely open with an acronym ("SEO is a longer game...",
    caught by the trailing-period rule).
    """
    line = line.strip()
    if not line or len(line) > _MAX_HEADER_CHARS or line.endswith("."):
        return False
    letters = [char for char in line if char.isalpha()]
    return len(letters) >= 2 and all(char.isupper() for char in letters[:4])


def parse_document(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split raw file text into `(document_title, [(section_header, body), ...])`.

    The first non-header line is the document title (e.g. "Acme Corp Product FAQ"); it is
    lifted out so it can be prepended to every chunk from that file. Text appearing before
    the first header is kept as a section with an empty header.
    """
    doc_title = ""
    sections: list[tuple[str, str]] = []
    current_header = ""
    current_body: list[str] = []

    def flush() -> None:
        body = "\n".join(current_body).strip()
        if body or current_header:
            sections.append((current_header, body))

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not doc_title and not is_section_header(stripped):
            doc_title = stripped
            continue
        if is_section_header(stripped):
            flush()
            current_header = stripped
            current_body = []
        else:
            current_body.append(stripped)

    flush()
    return doc_title, sections


def _pack_sentences(body: str, target: int) -> list[str]:
    """Greedily pack whole sentences up to `target`, never cutting mid-sentence.

    Only reached for sections too long to fit one chunk; in the current corpus every
    section fits, but the corpus is not the contract.
    """
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY.split(body.strip()) if s.strip()]
    if not sentences:
        return []

    parts: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join(current + [sentence])
        if current and len(candidate) > target:
            parts.append(" ".join(current))
            # One sentence of overlap keeps context across the seam.
            current = [current[-1], sentence] if len(current) > 1 else [sentence]
        else:
            current.append(sentence)
    if current:
        parts.append(" ".join(current))

    # A single sentence longer than `target` is left intact: splitting it would defeat
    # the point of the module. The token budget in pipeline.py trims it if needed.
    return parts


def iter_chunks(
    text: str,
    doc_title: str | None = None,
    target: int = TARGET_CHARS,
    hard_max: int = HARD_MAX_CHARS,
) -> Iterator[tuple[str, str, int]]:
    """Yield `(chunk_text, section_header, part_index)` for one document."""
    parsed_title, sections = parse_document(text)
    title = doc_title or parsed_title

    for header, body in sections:
        overhead = len(title) + len(header) + 4  # the two prefix lines and their newlines
        bodies = (
            [body]
            if len(body) + overhead <= hard_max
            else _pack_sentences(body, max(target - overhead, MIN_CHUNK_CHARS))
        )
        for index, part in enumerate(bodies):
            lines = [f"[{title}]"] if title else []
            if header:
                lines.append(header)
            lines.append(part)
            chunk = "\n".join(line for line in lines if line).strip()
            if chunk:
                yield chunk, header, index


def split_into_sections(
    text: str,
    doc_title: str | None = None,
    target: int = TARGET_CHARS,
    hard_max: int = HARD_MAX_CHARS,
) -> list[str]:
    """Chunk texts for one document, each prefixed with its title and section header."""
    return [chunk for chunk, _, _ in iter_chunks(text, doc_title, target, hard_max)]


def load_section_chunks(data_dir: str) -> list[Document]:
    """Load every `.txt` under `data_dir` and chunk it on section boundaries."""
    directory = Path(data_dir)
    documents: list[Document] = []

    for path in sorted(directory.glob("**/*.txt")):
        text = path.read_text(encoding="utf-8")
        title, _ = parse_document(text)
        for chunk, header, part in iter_chunks(text):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": str(path),
                        "doc_title": title,
                        "section": header,
                        "part": part,
                    },
                )
            )
    return documents


def build_section_knowledge_base(data_dir: str) -> FAISS:
    """Drop-in alternative to `knowledge_base.build_knowledge_base` using section chunks."""
    print("Loading documents (section-aware chunking)...")
    chunks = load_section_chunks(data_dir)
    print(f"  Split into {len(chunks)} chunks")

    print("Building vector store...")
    vector_store = FAISS.from_documents(chunks, get_embeddings())
    print("  Done!\n")

    return vector_store
