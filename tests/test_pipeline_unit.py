"""Fast tests for prompt assembly and answer handling.

`ask_question` takes the vector store and the LLM as parameters, so both can be stubbed:
these tests need no FAISS index and no 1GB model download. Only the token-budget tests
touch the real tokenizer (a few MB, and already cached by the main suite).

The slow end-to-end tests live in test_pipeline.py.

Run: pytest tests/test_pipeline_unit.py -v
"""

import pytest

from src.pipeline import (
    MAX_INPUT_TOKENS,
    NO_CONTEXT_ANSWER,
    PROMPT_TEMPLATE,
    ask_question,
    build_context,
    count_tokens,
    format_result,
    source_label,
)


class FakeDocument:
    def __init__(self, page_content: str):
        self.page_content = page_content


class FakeVectorStore:
    """Minimal stand-in for FAISS: records its calls, returns canned chunks."""

    def __init__(self, chunks):
        self.chunks = [FakeDocument(text) for text in chunks]
        self.calls = []

    def similarity_search(self, query, k=3):
        self.calls.append((query, k))
        return self.chunks[:k]


class RecordingLLM:
    """Stub LLM that captures the prompt it was given."""

    def __init__(self, response="a generated answer"):
        self.response = response
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return [{"generated_text": self.response}]


@pytest.fixture
def store():
    return FakeVectorStore(
        [
            "GROWTH PACKAGE — $5,500/month. Best for scaling businesses.",
            "STARTER PACKAGE — $2,500/month. Best for small businesses.",
            "PAYMENT TERMS. All packages are billed monthly on the 1st.",
        ]
    )


@pytest.fixture
def llm():
    return RecordingLLM()


# ────────────────────────────────
# Retrieval wiring
# ────────────────────────────────
class TestRetrievalWiring:
    def test_retrieves_k_chunks(self, store, llm):
        ask_question(store, llm, "What does Growth cost?", k=2)
        assert store.calls == [("What does Growth cost?", 2)]

    def test_defaults_to_three_chunks(self, store, llm):
        ask_question(store, llm, "What does Growth cost?")
        assert store.calls[0][1] == 3

    def test_sources_are_the_retrieved_chunks(self, store, llm):
        result = ask_question(store, llm, "What does Growth cost?")
        assert result["sources"] == [chunk.page_content for chunk in store.chunks]

    def test_question_is_stripped_before_searching(self, store, llm):
        ask_question(store, llm, "   spaced out   ")
        assert store.calls[0][0] == "spaced out"


# ────────────────────────────────
# Prompt assembly
# ────────────────────────────────
class TestPromptAssembly:
    def test_prompt_contains_context_and_question(self, store, llm):
        ask_question(store, llm, "What does Growth cost?")
        prompt = llm.prompts[0]
        assert "GROWTH PACKAGE — $5,500/month" in prompt
        assert "Client question: What does Growth cost?" in prompt
        assert prompt.endswith("Answer:")

    def test_context_keeps_ranking_order(self):
        context = build_context(["first chunk.", "second chunk."], "q")
        assert context.index("first") < context.index("second")

    def test_answer_is_the_generated_text_only(self, store):
        result = ask_question(store, RecordingLLM("  $5,500 per month.  "), "cost?")
        assert result["answer"] == "$5,500 per month."
        assert "Context:" not in result["answer"]


# ────────────────────────────────
# Token budget
# ────────────────────────────────
class TestTokenBudget:
    """`get_llm()` truncates at 512 tokens, and the question sits *after* the context in
    PROMPT_TEMPLATE — so an oversized context silently deletes the question rather than
    the surplus context. These tests pin that down."""

    @pytest.fixture
    def oversized_chunks(self):
        sentence = "The Growth package includes full-funnel marketing for scaling teams. "
        return [sentence * 30, sentence * 30, sentence * 30]

    def test_the_naive_approach_would_overflow(self, oversized_chunks):
        """Guard for the test below: without budgeting these chunks really do overflow."""
        naive = PROMPT_TEMPLATE.format(context="\n\n".join(oversized_chunks), question="cost?")
        assert count_tokens(naive) > MAX_INPUT_TOKENS

    def test_assembled_prompt_fits_the_input_window(self, oversized_chunks):
        store = FakeVectorStore(oversized_chunks)
        llm = RecordingLLM()
        ask_question(store, llm, "How much does the Growth package cost?")
        assert count_tokens(llm.prompts[0]) <= MAX_INPUT_TOKENS

    def test_question_survives_a_huge_context(self, oversized_chunks):
        store = FakeVectorStore(oversized_chunks)
        llm = RecordingLLM()
        ask_question(store, llm, "How much does the Growth package cost?")
        assert llm.prompts[0].endswith("Client question: How much does the Growth package cost?\n\nAnswer:")

    def test_sources_still_report_everything_retrieved(self, oversized_chunks):
        """Trimming affects the prompt, not the record of what was retrieved."""
        store = FakeVectorStore(oversized_chunks)
        result = ask_question(store, RecordingLLM(), "cost?")
        assert len(result["sources"]) == 3

    def test_context_is_trimmed_at_a_sentence_boundary(self, oversized_chunks):
        context = build_context(oversized_chunks, "cost?")
        assert context.rstrip().endswith(".")


# ────────────────────────────────
# Degenerate inputs
# ────────────────────────────────
class TestDegenerateInputs:
    @pytest.mark.parametrize("question", ["", "   ", "\n"])
    def test_blank_question_never_reaches_the_model(self, store, llm, question):
        result = ask_question(store, llm, question)
        assert llm.prompts == []
        assert result == {"answer": NO_CONTEXT_ANSWER, "sources": []}

    def test_empty_retrieval_returns_a_refusal(self, llm):
        result = ask_question(FakeVectorStore([]), llm, "anything?")
        assert result["answer"] == NO_CONTEXT_ANSWER
        assert result["sources"] == []
        assert llm.prompts == []

    def test_blank_generation_falls_back_to_a_refusal(self, store):
        result = ask_question(store, RecordingLLM("   "), "cost?")
        assert result["answer"] == NO_CONTEXT_ANSWER


# ────────────────────────────────
# CLI formatting
# ────────────────────────────────
class TestFormatting:
    def test_labels_section_chunks(self):
        chunk = "[Starter marketing agency - Pricing Packages]\nGROWTH PACKAGE — $5,500/month\nBest for scaling."
        assert source_label(chunk) == (
            "Starter marketing agency - Pricing Packages › GROWTH PACKAGE — $5,500/month"
        )

    def test_stock_chunks_have_no_label(self):
        assert source_label("Best for scaling businesses that need a full-funnel approach.") is None

    def test_output_matches_the_readme_shape(self, store, llm):
        rendered = format_result(ask_question(store, llm, "cost?"))
        assert "📄 Sources:" in rendered
        assert "💬 Answer: a generated answer" in rendered
        assert "  1. " in rendered

    def test_handles_a_result_with_no_sources(self):
        rendered = format_result({"answer": NO_CONTEXT_ANSWER, "sources": []})
        assert "(none)" in rendered
