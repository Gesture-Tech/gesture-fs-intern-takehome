"""Tests for the post-retrieval layer.

Every function here is pure, so these run without the models.

Run: pytest tests/test_retrieval.py -v
"""

from __future__ import annotations

import pytest

from src.retrieval import (
    DISTANCE_FLOOR,
    Passage,
    dedupe,
    expand,
    fit_budget,
    gate,
    retrieve,
    search,
)


class FakeDoc:
    def __init__(self, content: str, source: str = "/data/pricing.txt") -> None:
        self.page_content = content
        self.metadata = {"source": source}


class ScoredStore:
    """A store that reports distances, like FAISS does."""

    def __init__(self, hits: list[tuple[FakeDoc, float]]) -> None:
        self.hits = hits
        self.last_k: int | None = None

    def similarity_search_with_score(self, query: str, k: int = 4):
        self.last_k = k
        return self.hits[:k]


class UnscoredStore:
    """A store that cannot report distances."""

    def __init__(self, docs: list[FakeDoc]) -> None:
        self.docs = docs

    def similarity_search(self, query: str, k: int = 4) -> list[FakeDoc]:
        return self.docs[:k]


# ────────────────────────────────
# gate
# ────────────────────────────────
class TestGate:
    def test_keeps_competitive_hits(self) -> None:
        scored = [(FakeDoc("a"), 0.50), (FakeDoc("b"), 0.55), (FakeDoc("c"), 0.70)]
        assert len(gate(scored, ratio=1.6, floor=DISTANCE_FLOOR)) == 3

    def test_drops_hits_far_behind_the_best(self) -> None:
        # 1.30 is 2.6x the best distance, well outside the ratio.
        scored = [(FakeDoc("close"), 0.50), (FakeDoc("far"), 1.30)]
        kept = gate(scored, ratio=1.6, floor=DISTANCE_FLOOR)
        assert [doc.page_content for doc, _ in kept] == ["close"]

    def test_drops_everything_when_nothing_is_close_enough(self) -> None:
        scored = [(FakeDoc("a"), 1.80), (FakeDoc("b"), 1.85)]
        assert gate(scored, ratio=1.6, floor=DISTANCE_FLOOR) == []

    def test_sorts_by_distance(self) -> None:
        scored = [(FakeDoc("worse"), 0.60), (FakeDoc("best"), 0.50)]
        kept = gate(scored, ratio=1.6, floor=DISTANCE_FLOOR)
        assert [doc.page_content for doc, _ in kept] == ["best", "worse"]

    def test_empty_input(self) -> None:
        assert gate([], ratio=1.6, floor=DISTANCE_FLOOR) == []


# ────────────────────────────────
# expand
# ────────────────────────────────
class TestExpand:
    @pytest.fixture
    def doc_file(self, tmp_path):
        path = tmp_path / "pricing.txt"
        path.write_text(
            "Pricing Packages\n"
            "\n"
            "GROWTH PACKAGE — $5,500/month\n"
            "Best for scaling businesses that need a full-funnel approach.\n"
            "\n"
            "ENTERPRISE PACKAGE — $12,000/month\n"
            "Best for established brands.\n",
            encoding="utf-8",
        )
        return str(path)

    def test_stranded_heading_grows_back_into_its_paragraph(self, doc_file: str) -> None:
        expanded = expand("GROWTH PACKAGE — $5,500/month", doc_file, {})
        assert "Best for scaling businesses" in expanded

    def test_does_not_bleed_into_the_next_paragraph(self, doc_file: str) -> None:
        expanded = expand("GROWTH PACKAGE — $5,500/month", doc_file, {})
        assert "ENTERPRISE" not in expanded

    def test_matches_despite_encoding_mojibake(self, doc_file: str) -> None:
        """The loader can hand us a chunk whose dash was decoded as cp1252."""
        mojibake = "GROWTH PACKAGE â€” $5,500/month"
        expanded = expand(mojibake, doc_file, {})
        assert "Best for scaling businesses" in expanded
        assert "â€”" not in expanded  # and the repaired text comes back clean

    def test_unreadable_source_returns_the_chunk_unchanged(self) -> None:
        assert expand("some text", "/does/not/exist.txt", {}) == "some text"

    def test_missing_source_path_returns_the_chunk_unchanged(self) -> None:
        assert expand("some text", "", {}) == "some text"

    def test_reads_each_file_only_once(self, doc_file: str) -> None:
        cache: dict[str, list[str]] = {}
        expand("GROWTH PACKAGE — $5,500/month", doc_file, cache)
        expand("ENTERPRISE PACKAGE — $12,000/month", doc_file, cache)
        assert list(cache) == [doc_file]


class TestExpandGrowsBareTitles:
    """A document's own title is a paragraph with no answerable content.

    Found by hand-testing: "what is the marketing?" retrieved the literal
    title "Starter marketing agency - Services" and nothing else, and the
    250M-parameter LLM produced "Services" as its best guess from a context
    that carried no real information.
    """

    @pytest.fixture
    def doc_file(self, tmp_path):
        path = tmp_path / "services.txt"
        path.write_text(
            "Starter marketing agency - Services\n"
            "\n"
            "SOCIAL MEDIA MANAGEMENT\n"
            "We manage your brand's presence across Instagram and TikTok.\n"
            "\n"
            "SEARCH ENGINE OPTIMIZATION\n"
            "Our SEO service includes technical audits and keyword research.\n",
            encoding="utf-8",
        )
        return str(path)

    def test_a_bare_title_grows_into_the_section_that_follows(self, doc_file: str) -> None:
        expanded = expand("Starter marketing agency - Services", doc_file, {})
        assert "SOCIAL MEDIA MANAGEMENT" in expanded
        assert "brand's presence" in expanded

    def test_growth_stops_at_one_section_and_does_not_cascade(self, doc_file: str) -> None:
        expanded = expand("Starter marketing agency - Services", doc_file, {})
        assert "SEARCH ENGINE OPTIMIZATION" not in expanded

    def test_a_title_with_nothing_after_it_is_returned_as_is(self) -> None:
        # No second paragraph to grow into: nothing to do but return it.
        assert expand("Lone Title", "", {}) == "Lone Title"

    def test_a_substantial_paragraph_is_not_grown(self, doc_file: str) -> None:
        # The SEO section is well over the title threshold on its own, so
        # expanding it should not also pull in trailing content it doesn't
        # need.
        expanded = expand("SEARCH ENGINE OPTIMIZATION", doc_file, {})
        assert "keyword research" in expanded
        assert "SOCIAL MEDIA" not in expanded


# ────────────────────────────────
# dedupe
# ────────────────────────────────
class TestDedupe:
    def test_collapses_identical_passages(self) -> None:
        passages = [Passage("same text", "a.txt"), Passage("same text", "a.txt")]
        assert len(dedupe(passages)) == 1

    def test_drops_a_passage_contained_in_an_earlier_one(self) -> None:
        passages = [
            Passage("GROWTH PACKAGE costs $5,500 and includes SEO", "p.txt"),
            Passage("GROWTH PACKAGE", "p.txt"),
        ]
        assert [p.text for p in dedupe(passages)] == [
            "GROWTH PACKAGE costs $5,500 and includes SEO"
        ]

    def test_a_later_passage_can_subsume_an_earlier_fragment(self) -> None:
        passages = [
            Passage("GROWTH PACKAGE", "p.txt"),
            Passage("GROWTH PACKAGE costs $5,500", "p.txt"),
        ]
        assert [p.text for p in dedupe(passages)] == ["GROWTH PACKAGE costs $5,500"]

    def test_keeps_distinct_passages_in_order(self) -> None:
        passages = [Passage("alpha", "a.txt"), Passage("beta", "b.txt")]
        assert [p.text for p in dedupe(passages)] == ["alpha", "beta"]


# ────────────────────────────────
# fit_budget
# ────────────────────────────────
class TestFitBudget:
    def test_trims_the_tail_that_does_not_fit(self) -> None:
        passages = [Passage("a" * 60, "f.txt"), Passage("b" * 60, "f.txt")]
        assert len(fit_budget(passages, max_chars=100)) == 1

    def test_keeps_everything_that_fits(self) -> None:
        passages = [Passage("a" * 40, "f.txt"), Passage("b" * 40, "f.txt")]
        assert len(fit_budget(passages, max_chars=100)) == 2

    def test_always_keeps_the_best_passage_even_if_oversized(self) -> None:
        passages = [Passage("a" * 5000, "f.txt")]
        assert len(fit_budget(passages, max_chars=100)) == 1


# ────────────────────────────────
# search fallback
# ────────────────────────────────
class TestSearch:
    def test_uses_scores_when_the_store_reports_them(self) -> None:
        store = ScoredStore([(FakeDoc("a"), 0.4)])
        assert search(store, "q", 4) == [(store.hits[0][0], 0.4)]

    def test_falls_back_for_stores_without_scores(self) -> None:
        store = UnscoredStore([FakeDoc("a"), FakeDoc("b")])
        assert [score for _, score in search(store, "q", 4)] == [0.0, 0.0]


# ────────────────────────────────
# retrieve, end to end on fakes
# ────────────────────────────────
class TestRetrieve:
    def test_returns_at_most_k_passages(self) -> None:
        # Distances are near-identical so the gate keeps them all and only the
        # k cutoff is under test, whatever RELEVANCE_RATIO happens to be.
        store = ScoredStore([(FakeDoc(f"chunk {i}"), 0.5 + i * 0.001) for i in range(10)])
        assert len(retrieve(store, "q", k=3)) == 3

    def test_over_fetches_before_filtering(self) -> None:
        store = ScoredStore([(FakeDoc("a"), 0.5)])
        retrieve(store, "q", k=3)
        assert store.last_k == 12

    def test_returns_nothing_when_the_corpus_is_irrelevant(self) -> None:
        store = ScoredStore([(FakeDoc("unrelated"), 1.9)])
        assert retrieve(store, "q", k=3) == []

    def test_attributes_each_passage_to_its_file(self) -> None:
        store = ScoredStore([(FakeDoc("chunk", "/data/faq.txt"), 0.5)])
        assert retrieve(store, "q", k=3)[0].source == "faq.txt"

    def test_noise_behind_a_strong_match_is_dropped(self) -> None:
        store = ScoredStore(
            [
                (FakeDoc("the answer", "/data/faq.txt"), 0.50),
                (FakeDoc("unrelated HR policy", "/data/handbook.txt"), 1.40),
            ]
        )
        kept = retrieve(store, "q", k=3)
        assert [p.text for p in kept] == ["the answer"]


class TestWordlessQuestions:
    def test_a_question_with_no_words_retrieves_nothing(self) -> None:
        store = ScoredStore([(FakeDoc("anything"), 0.5)])
        for junk in ["", "   ", "?", "!!!???", "...", "-"]:
            assert retrieve(store, junk, k=3) == [], f"{junk!r} should retrieve nothing"

    def test_the_store_is_not_even_searched(self) -> None:
        store = ScoredStore([(FakeDoc("anything"), 0.5)])
        retrieve(store, "???", k=3)
        assert store.last_k is None
