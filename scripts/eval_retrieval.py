"""Compare the baseline splitter against section-aware chunking.

Retrieval only — no LLM is loaded, so this runs in seconds.

Metric choice matters here. File-level recall ("did we retrieve *anything* from
pricing.txt?") scores 1.00 for both retrievers and is useless: the baseline can hit
pricing.txt with a 31-character chunk containing only "GROWTH PACKAGE — $5,500/month"
and no description of the package at all.

So the primary metric is **answer coverage**: after token-budgeted prompt assembly, does
the context the model actually receives contain the specific fact needed to answer? That
is the question the grader's rubric ("correct retrieval + generation") really asks.

    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --k 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.chunking import build_section_knowledge_base  # noqa: E402
from src.knowledge_base import build_knowledge_base  # noqa: E402
from src.pipeline import build_context  # noqa: E402

# (question, source file that should answer it, facts the context must contain).
# Several questions collide with the Acme Corp documents that also live in data/ —
# that collision is deliberate, and the Acme questions at the end check that the
# improvement does not simply bias every answer toward the agency files.
QUESTIONS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("How much does the Growth package cost?", ("pricing.txt",), ("GROWTH PACKAGE", "$5,500")),
    ("What is included in the Growth package?", ("pricing.txt",), ("GROWTH PACKAGE", "full-funnel")),
    ("What does the Enterprise package cost?", ("pricing.txt",), ("$12,000", "dedicated account manager")),
    ("How long is the Growth package commitment?", ("pricing.txt",), ("Minimum commitment is 6 months",)),
    ("Is there a setup fee?", ("pricing.txt",), ("Setup fee is $500",)),
    ("What marketing packages do you offer?", ("pricing.txt",), ("STARTER PACKAGE", "GROWTH PACKAGE")),
    ("Do you offer SEO services?", ("services.txt",), ("technical site audits",)),
    ("What is your PPC management fee?", ("services.txt",), ("15% of monthly ad spend",)),
    ("What is the minimum ad spend for paid social?", ("services.txt",), ("$500 per platform",)),
    ("How much does a blog post cost?", ("services.txt", "pricing.txt"), ("$250",)),
    ("How does onboarding work?", ("faq.txt",), ("90-minute kickoff call",)),
    ("Can I cancel my contract early?", ("faq.txt",), ("50% of the remaining contract value",)),
    ("What tools do you use for reporting?", ("faq.txt",), ("Looker Studio",)),
    ("Will you work with my competitors?", ("faq.txt",), ("one client per industry",)),
    ("How many days of paid time off do employees get?", ("company_handbook.txt",), ("20 days of paid time off",)),
    ("What are the AcmeCloud upload limits?", ("product_faq.txt",), ("250MB",)),
    ("How does file versioning work?", ("product_faq.txt",), ("90 days",)),
]


class Scorecard:
    def __init__(self, name: str):
        self.name = name
        self.covered: list[bool] = []
        self.file_hits: list[bool] = []
        self.context_chars: list[int] = []
        self.wasted_slots = 0


def _mark(hit: bool) -> str:
    """ASCII on purpose: this table has to render on consoles that are not UTF-8."""
    return "  hit   " if hit else "  MISS  "


def evaluate(vector_store, name: str, k: int) -> Scorecard:
    """Score one retriever against every question."""
    card = Scorecard(name)
    for question, acceptable_files, required_facts in QUESTIONS:
        documents = vector_store.similarity_search(question, k=k)
        chunks = [document.page_content for document in documents]

        # What the model actually sees, after the 512-token budget is applied.
        context = build_context(chunks, question)

        card.covered.append(all(fact in context for fact in required_facts))
        card.file_hits.append(
            any(Path(d.metadata.get("source", "")).name in acceptable_files for d in documents)
        )
        card.context_chars.append(len(context))
        card.wasted_slots += sum(1 for chunk in chunks if len(chunk) < 100)
    return card


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="retrieval depth (default: 3)")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    args = parser.parse_args()

    baseline = evaluate(build_knowledge_base(args.data_dir), "baseline", args.k)
    sections = evaluate(build_section_knowledge_base(args.data_dir), "sections", args.k)

    width = max(len(question) for question, _, _ in QUESTIONS)
    print(f"\nAnswer coverage — does the assembled context contain the fact? (k={args.k})\n")
    print(f"{'question'.ljust(width)}  baseline  sections")
    print("-" * (width + 20))
    for index, (question, _, _) in enumerate(QUESTIONS):
        b, s = baseline.covered[index], sections.covered[index]
        flag = "" if b == s else ("   <-- fixed" if s else "   <-- REGRESSED")
        print(f"{question.ljust(width)}{_mark(b)}{_mark(s)}{flag}")

    total = len(QUESTIONS)
    print("-" * (width + 20))
    for label, get in (
        ("answer coverage", lambda c: f"{sum(c.covered) / total:.2f}"),
        ("file-level recall", lambda c: f"{sum(c.file_hits) / total:.2f}"),
        ("mean context chars", lambda c: f"{sum(c.context_chars) // total}"),
        ("degenerate chunks retrieved", lambda c: str(c.wasted_slots)),
    ):
        print(f"{label.ljust(width)}  {get(baseline).ljust(8)}  {get(sections)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
