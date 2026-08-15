"""Post-retrieval processing.

`knowledge_base.py` splits documents on a 500-character budget. Any section
longer than that gets broken again on a single newline, which strands
fragments: a heading with no body ("GROWTH PACKAGE - $5,500/month"), or a
sentence that begins mid-clause ("positions but we do guarantee..."). Nine of
this corpus's thirty-eight chunks are fragments like that.

Fragments retrieve *well* - a heading embeds close to a question about it - so
they reach the top of the results and then occupy a context slot without
carrying the information needed to answer. A question about the Growth package
fills two of its three slots with bare headings.

The corpus also holds two unrelated companies (a marketing agency and Acme
Corp), and `similarity_search` returns k chunks whether or not any of them are
relevant, so HR policy leaks into client answers and the prompt's "I don't have
enough information" branch can never fire.

This module sits between the vector store and the prompt:

    search wide -> gate -> expand -> dedupe -> budget -> take k

It reads the source documents to recover the paragraph a chunk was cut from.
It does not modify the knowledge base.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, NamedTuple, Sequence

# Fetch this many times k before filtering, so the gate has candidates to
# discard and deduplication has room to collapse fragments.
OVERFETCH = 4

# FAISS returns L2 distance here: lower is better.
#
# Calibrated over 23 queries against this corpus:
#   in-corpus  (15 queries, must return sources) : 0.435 - 1.199
#   out-of-corpus (8 queries, should return none): 1.654 - 1.894
# The two sets do not overlap; FLOOR is the midpoint of the gap.
DISTANCE_FLOOR = 1.43

# Keep hits within this multiple of the best distance.
#
# Swept over 30 queries, counting result sets that mix the two companies in
# the corpus against queries whose answering paragraph is lost:
#
#   ratio   mixed sets   lost answer paragraphs
#   1.15        0            2
#   1.20        1            1
#   1.60        5            1
#
# One query ("Is there a setup fee?") misses its paragraph at every ratio, so
# that miss is a ranking limit rather than something the gate causes. 1.20 is
# the knee: it removes four of the five mixed sets at no extra cost.
RELEVANCE_RATIO = 1.2

# get_llm() truncates the prompt at 512 tokens and the template puts the
# question *after* the context, so an oversized context silently drops the
# question. At roughly 4 characters per token this leaves room for the
# template and the question.
CONTEXT_CHAR_BUDGET = 1500

# A matched paragraph shorter than this is treated as title-only and grown
# into the paragraph that follows. Set below the shortest genuine one-line
# answer in this corpus ("Setup fee is $500 one-time." is 28 characters) and
# above the longest bare document title ("Starter marketing agency - Pricing
# Packages" is 44 characters), so it catches titles without swallowing short
# real answers.
MIN_PASSAGE_CHARS = 50

_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")


class Passage(NamedTuple):
    """A piece of context ready to go into the prompt."""

    text: str
    source: str  # bare filename, for attribution


def _skeleton(text: str) -> str:
    """Reduce text to lowercase ASCII alphanumerics.

    Used to compare a chunk with its source paragraph. The pre-built loader
    opens files without an explicit encoding, so on a Windows console a chunk
    can carry mojibake where the file holds a UTF-8 dash. Mojibake only ever
    produces non-ASCII characters, so ignoring everything outside [A-Za-z0-9]
    makes the comparison encoding-independent.
    """
    return _NON_ALNUM.sub("", text).lower()


def _paragraphs(path: str, cache: dict[str, list[str]]) -> list[str]:
    """Blank-line-separated paragraphs of a source file, read once."""
    if path not in cache:
        try:
            raw = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError):
            cache[path] = []
        else:
            cache[path] = [p.strip() for p in raw.split("\n\n") if p.strip()]
    return cache[path]


def search(vector_store: Any, question: str, n: int) -> list[tuple[Any, float]]:
    """Fetch n candidates with their distances.

    Falls back to an unscored search for stores that cannot report distances;
    every candidate then scores 0.0, which makes the gate a no-op.
    """
    scorer = getattr(vector_store, "similarity_search_with_score", None)
    if scorer is None:
        return [(doc, 0.0) for doc in vector_store.similarity_search(question, k=n)]
    return list(scorer(question, k=n))


def gate(
    scored: Sequence[tuple[Any, float]],
    ratio: float = RELEVANCE_RATIO,
    floor: float = DISTANCE_FLOOR,
) -> list[tuple[Any, float]]:
    """Keep only candidates that are competitive with the best match.

    Returns nothing at all when even the best match is beyond `floor`, which
    is what lets the prompt's "I don't have enough information" branch fire.
    """
    if not scored:
        return []
    ranked = sorted(scored, key=lambda pair: pair[1])
    best = ranked[0][1]
    if best > floor:
        return []
    return [pair for pair in ranked if pair[1] <= best * ratio]


def expand(text: str, source: str, cache: dict[str, list[str]]) -> str:
    """Grow a chunk back into the paragraph it was cut from.

    Retrieval stays on the small chunk, where the embedding is sharp; the
    model gets the whole paragraph. Returns the chunk unchanged when the
    source cannot be read or the paragraph cannot be located.

    A document's title is its own blank-line-delimited paragraph
    ("Starter marketing agency - Services"), so it has nothing to grow
    into by this rule alone - it already *is* the whole paragraph. But a
    title carries no answerable content, and its words ("marketing",
    "agency") are generic enough to pass the relevance gate on vague
    questions ("what is the marketing?"), handing the model a context
    with nothing in it. When the matched paragraph is that short, pull in
    the paragraph that follows, the way a reader's eye keeps going past a
    heading.
    """
    needle = _skeleton(text)
    if not needle:
        return text
    paragraphs = _paragraphs(source, cache)
    for i, paragraph in enumerate(paragraphs):
        if needle in _skeleton(paragraph):
            if len(paragraph) < MIN_PASSAGE_CHARS and i + 1 < len(paragraphs):
                return f"{paragraph}\n\n{paragraphs[i + 1]}"
            return paragraph
    return text


def dedupe(passages: Sequence[Passage]) -> list[Passage]:
    """Drop passages already covered by an earlier one.

    Two fragments of the same section expand to the same paragraph, and an
    unexpanded fragment is a substring of the paragraph that follows it.
    Collapsing both cases frees context slots for genuinely new material.
    """
    kept: list[Passage] = []
    skeletons: list[str] = []
    for passage in passages:
        key = _skeleton(passage.text)
        if any(key in seen for seen in skeletons):
            continue
        # A longer passage can subsume one already kept.
        covered = [i for i, seen in enumerate(skeletons) if seen in key]
        for i in reversed(covered):
            del kept[i]
            del skeletons[i]
        kept.append(passage)
        skeletons.append(key)
    return kept


def fit_budget(passages: Sequence[Passage], max_chars: int = CONTEXT_CHAR_BUDGET) -> list[Passage]:
    """Trim the tail so the assembled context stays inside the token budget.

    Always keeps the first passage, even if it alone exceeds the budget: a
    truncated best answer beats no answer.
    """
    kept: list[Passage] = []
    used = 0
    for passage in passages:
        if kept and used + len(passage.text) > max_chars:
            break
        kept.append(passage)
        used += len(passage.text)
    return kept


def retrieve(
    vector_store: Any,
    question: str,
    k: int = 3,
    *,
    ratio: float = RELEVANCE_RATIO,
    floor: float = DISTANCE_FLOOR,
    max_chars: int = CONTEXT_CHAR_BUDGET,
) -> list[Passage]:
    """Return the passages to put in the prompt, best match first."""
    # Punctuation alone is not a question, and there is nothing to search for.
    if not _skeleton(question):
        return []

    candidates = gate(search(vector_store, question, k * OVERFETCH), ratio, floor)

    cache: dict[str, list[str]] = {}
    passages = []
    for doc, _score in candidates:
        source = getattr(doc, "metadata", {}).get("source", "")
        passages.append(Passage(expand(doc.page_content, source, cache), os.path.basename(source)))

    return fit_budget(dedupe(passages), max_chars)[:k]
