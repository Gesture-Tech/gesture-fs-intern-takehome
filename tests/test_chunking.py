"""Tests for section-aware chunking.

These load no models and touch no network — they run in milliseconds.

Run: pytest tests/test_chunking.py -v
"""

from pathlib import Path

import pytest

from src.chunking import (
    HARD_MAX_CHARS,
    is_section_header,
    load_section_chunks,
    parse_document,
    split_into_sections,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICING = (DATA_DIR / "pricing.txt").read_text(encoding="utf-8")


# ────────────────────────────────
# Header detection
# ────────────────────────────────
class TestHeaderDetection:
    @pytest.mark.parametrize(
        "line",
        [
            "GROWTH PACKAGE — $5,500/month",
            "SOCIAL MEDIA MANAGEMENT",
            "SEARCH ENGINE OPTIMIZATION (SEO)",
            "ADD-ONS (available with any package)",
            "HOW DOES ONBOARDING WORK?",
            "WHAT IS ACMECLOUD?",
        ],
    )
    def test_recognises_section_headers(self, line):
        assert is_section_header(line)

    @pytest.mark.parametrize(
        "line",
        [
            "Starter marketing agency - Pricing Packages",  # document title
            "Best for scaling businesses that need a full-funnel approach.",
            "AcmeCloud is our flagship cloud storage and collaboration platform.",
            "SEO is a longer game and organic traffic improvements take months.",  # acronym body
            "A/B testing is standard across all campaigns.",
            "",
        ],
    )
    def test_rejects_body_text(self, line):
        assert not is_section_header(line)


# ────────────────────────────────
# Document parsing
# ────────────────────────────────
class TestParseDocument:
    def test_extracts_document_title(self):
        title, _ = parse_document(PRICING)
        assert title == "Starter marketing agency - Pricing Packages"

    def test_finds_every_section(self):
        _, sections = parse_document(PRICING)
        headers = [header for header, _ in sections]
        assert "GROWTH PACKAGE — $5,500/month" in headers
        assert "PAYMENT TERMS" in headers
        assert len(sections) == 5

    def test_section_bodies_are_not_empty(self):
        _, sections = parse_document(PRICING)
        assert all(body.strip() for _, body in sections)


# ────────────────────────────────
# Chunk quality
# ────────────────────────────────
class TestChunkQuality:
    def test_package_name_and_description_stay_together(self):
        """The defect this module exists to fix.

        The stock 500-char splitter emits 'GROWTH PACKAGE — $5,500/month' as its own
        31-character chunk and the paragraph describing the package as a separate chunk
        that never names it.
        """
        chunks = split_into_sections(PRICING)
        growth = [c for c in chunks if "GROWTH PACKAGE" in c]
        assert len(growth) == 1, "the Growth package should live in exactly one chunk"
        assert "$5,500/month" in growth[0]
        assert "full-funnel" in growth[0], "name and description must be in the same chunk"

    def test_every_chunk_carries_its_document_title(self):
        chunks = split_into_sections(PRICING)
        assert chunks, "expected at least one chunk"
        for chunk in chunks:
            assert chunk.startswith("[Starter marketing agency - Pricing Packages]")

    def test_no_chunk_exceeds_the_hard_maximum(self):
        for chunk in load_section_chunks(str(DATA_DIR)):
            assert len(chunk.page_content) <= HARD_MAX_CHARS

    def test_no_chunk_is_cut_mid_sentence(self):
        for chunk in load_section_chunks(str(DATA_DIR)):
            assert chunk.page_content.rstrip().endswith((".", "!", "?"))

    def test_no_degenerate_fragments(self):
        """The baseline splitter produces 31- and 36-character orphan chunks."""
        for chunk in load_section_chunks(str(DATA_DIR)):
            assert len(chunk.page_content) > 100


# ────────────────────────────────
# Cross-corpus separation
# ────────────────────────────────
class TestCorpusSeparation:
    def test_acme_chunks_identify_themselves(self):
        """data/ holds two unrelated corpora; every vector should say which it came from."""
        chunks = load_section_chunks(str(DATA_DIR))
        acme = [c for c in chunks if "product_faq" in c.metadata["source"]]
        assert acme, "expected chunks from product_faq.txt"
        assert all(c.page_content.startswith("[Acme Corp Product FAQ]") for c in acme)

    def test_agency_chunks_identify_themselves(self):
        chunks = load_section_chunks(str(DATA_DIR))
        pricing = [c for c in chunks if "pricing" in c.metadata["source"]]
        assert pricing
        assert all("marketing agency" in c.page_content for c in pricing)

    def test_metadata_records_section_and_source(self):
        chunks = load_section_chunks(str(DATA_DIR))
        growth = next(c for c in chunks if "GROWTH PACKAGE" in c.page_content)
        assert growth.metadata["section"] == "GROWTH PACKAGE — $5,500/month"
        assert growth.metadata["source"].endswith("pricing.txt")
        assert growth.metadata["doc_title"] == "Starter marketing agency - Pricing Packages"
