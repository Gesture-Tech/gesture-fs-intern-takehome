"""Fast unit tests for the pipeline.

These use stand-in objects instead of the real FAISS store and LLM, so they
run in milliseconds and can assert things the integration tests cannot:
what the prompt actually contains, how k is passed through, and how the
edge cases behave.

Run: pytest tests/test_pipeline_unit.py -v
"""

from __future__ import annotations

import pytest

from src import retrieval
from src.pipeline import PROMPT_TEMPLATE, ask_question, parse_args, validate_data_dir


class FakeDoc:
    def __init__(self, content: str, source: str = "pricing.txt") -> None:
        self.page_content = content
        self.metadata = {"source": f"/data/{source}"}


class FakeVectorStore:
    """Records how it was searched so tests can assert on the call."""

    def __init__(self, docs: list[FakeDoc]) -> None:
        self.docs = docs
        self.last_query: str | None = None
        self.last_k: int | None = None

    def similarity_search(self, query: str, k: int = 4) -> list[FakeDoc]:
        self.last_query = query
        self.last_k = k
        return self.docs[:k]


class FakeLLM:
    """Records the prompt it received and returns a canned answer."""

    def __init__(self, reply: str = "  $5,500/month  ") -> None:
        self.reply = reply
        self.last_prompt: str | None = None

    def __call__(self, prompt: str) -> list[dict[str, str]]:
        self.last_prompt = prompt
        return [{"generated_text": self.reply}]


@pytest.fixture
def store() -> FakeVectorStore:
    return FakeVectorStore(
        [
            FakeDoc("GROWTH PACKAGE - $5,500/month", "pricing.txt"),
            FakeDoc("SEO keyword tracking and blog posts", "services.txt"),
            FakeDoc("Onboarding takes two weeks", "faq.txt"),
            FakeDoc("This chunk should not be retrieved", "faq.txt"),
        ]
    )


# ────────────────────────────────
# Retrieval wiring
# ────────────────────────────────
class TestRetrievalWiring:
    def test_searches_with_the_users_question(self, store: FakeVectorStore) -> None:
        ask_question(store, FakeLLM(), "How much is Growth?")
        assert store.last_query == "How much is Growth?"

    def test_returns_three_passages_by_default(self, store: FakeVectorStore) -> None:
        result = ask_question(store, FakeLLM(), "anything")
        assert len(result["sources"]) == 3

    def test_searches_wider_than_k_so_it_has_candidates_to_filter(
        self, store: FakeVectorStore
    ) -> None:
        ask_question(store, FakeLLM(), "anything")
        assert store.last_k == 3 * retrieval.OVERFETCH

    def test_k_is_configurable(self, store: FakeVectorStore) -> None:
        result = ask_question(store, FakeLLM(), "anything", k=1)
        assert store.last_k == 1 * retrieval.OVERFETCH
        assert len(result["sources"]) == 1

    def test_sources_are_the_raw_chunk_text(self, store: FakeVectorStore) -> None:
        result = ask_question(store, FakeLLM(), "anything")
        assert result["sources"][0] == "GROWTH PACKAGE - $5,500/month"

    def test_reports_the_file_each_chunk_came_from(self, store: FakeVectorStore) -> None:
        result = ask_question(store, FakeLLM(), "anything")
        assert result["source_files"] == ["pricing.txt", "services.txt", "faq.txt"]


# ────────────────────────────────
# Prompt construction
# ────────────────────────────────
class TestPromptConstruction:
    def test_prompt_contains_every_retrieved_chunk(self, store: FakeVectorStore) -> None:
        llm = FakeLLM()
        result = ask_question(store, llm, "anything")
        assert llm.last_prompt is not None
        for chunk in result["sources"]:
            assert chunk in llm.last_prompt

    def test_prompt_contains_the_question(self, store: FakeVectorStore) -> None:
        llm = FakeLLM()
        ask_question(store, llm, "Can I cancel early?")
        assert "Can I cancel early?" in llm.last_prompt

    def test_prompt_uses_the_provided_template(self, store: FakeVectorStore) -> None:
        llm = FakeLLM()
        ask_question(store, llm, "anything")
        preamble = PROMPT_TEMPLATE.split("Context:")[0]
        assert llm.last_prompt.startswith(preamble)

    def test_unretrieved_chunks_stay_out_of_the_prompt(self, store: FakeVectorStore) -> None:
        llm = FakeLLM()
        ask_question(store, llm, "anything")
        assert "This chunk should not be retrieved" not in llm.last_prompt


# ────────────────────────────────
# Answer handling
# ────────────────────────────────
class TestAnswerHandling:
    def test_extracts_generated_text(self, store: FakeVectorStore) -> None:
        result = ask_question(store, FakeLLM("The Growth package is $5,500."), "anything")
        assert result["answer"] == "The Growth package is $5,500."

    def test_answer_is_stripped(self, store: FakeVectorStore) -> None:
        result = ask_question(store, FakeLLM("  padded answer \n"), "anything")
        assert result["answer"] == "padded answer"

    def test_empty_store_does_not_crash(self) -> None:
        result = ask_question(FakeVectorStore([]), FakeLLM(), "anything")
        assert result["sources"] == []
        assert isinstance(result["answer"], str)


# ────────────────────────────────
# CLI argument parsing
# ────────────────────────────────
class TestCLI:
    def test_defaults_to_interactive_mode(self) -> None:
        args = parse_args([])
        assert args.query is None
        assert args.top_k == 3

    def test_query_flag_captures_a_single_question(self) -> None:
        assert parse_args(["--query", "How much?"]).query == "How much?"

    def test_short_flags_work(self) -> None:
        args = parse_args(["-q", "How much?", "-k", "5"])
        assert args.query == "How much?"
        assert args.top_k == 5


# ────────────────────────────────
# Data directory validation
# ────────────────────────────────
class TestDataDirValidation:
    def test_missing_directory_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            validate_data_dir(str(tmp_path / "nope"))

    def test_directory_without_txt_files_raises(self, tmp_path) -> None:
        (tmp_path / "notes.md").write_text("not a txt file")
        with pytest.raises(FileNotFoundError, match="no .txt documents"):
            validate_data_dir(str(tmp_path))

    def test_returns_the_txt_files(self, tmp_path) -> None:
        (tmp_path / "pricing.txt").write_text("GROWTH PACKAGE")
        assert len(validate_data_dir(str(tmp_path))) == 1
