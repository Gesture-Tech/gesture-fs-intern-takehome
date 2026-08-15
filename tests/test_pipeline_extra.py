"""
Extra tests for the Q&A pipeline.

These use stub doubles instead of the real models, so they cover the
retrieval/prompt/CLI wiring in milliseconds — no downloads required.

Run: pytest tests/test_pipeline_extra.py -v
"""

import pytest

import src.pipeline as pipeline
from src.pipeline import NO_ANSWER, PROMPT_TEMPLATE, ask_question, format_result, main

CHUNKS = [
    "GROWTH PACKAGE - $5,500/month. Best for scaling businesses.",
    "STARTER PACKAGE - $2,500/month. Best for small businesses.",
    "ENTERPRISE PACKAGE - $12,000/month. Best for established brands.",
    "PAYMENT TERMS. All packages are billed monthly on the 1st.",
]


class FakeDoc:
    def __init__(self, page_content: str):
        self.page_content = page_content


class FakeVectorStore:
    """Returns the first k chunks and records how it was called."""

    def __init__(self, chunks=CHUNKS):
        self.chunks = chunks
        self.calls = []

    def similarity_search(self, query, k=3):
        self.calls.append((query, k))
        return [FakeDoc(chunk) for chunk in self.chunks[:k]]


class FakeLLM:
    """Records prompts and returns a canned generation."""

    def __init__(self, reply="The Growth package costs $5,500 per month."):
        self.reply = reply
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return [{"generated_text": self.reply}]


@pytest.fixture
def store():
    return FakeVectorStore()


@pytest.fixture
def llm():
    return FakeLLM()


# ────────────────────────────────
# Retrieval wiring
# ────────────────────────────────
class TestRetrievalWiring:
    def test_retrieves_three_chunks_by_default(self, store, llm):
        ask_question(store, llm, "How much is Growth?")
        assert store.calls == [("How much is Growth?", 3)]

    def test_k_is_configurable(self, store, llm):
        result = ask_question(store, llm, "How much is Growth?", k=2)
        assert store.calls[0][1] == 2
        assert len(result["sources"]) == 2

    def test_sources_are_the_retrieved_chunk_texts(self, store, llm):
        result = ask_question(store, llm, "How much is Growth?")
        assert result["sources"] == CHUNKS[:3]

    def test_question_is_stripped_before_search(self, store, llm):
        ask_question(store, llm, "  How much is Growth?\n")
        assert store.calls[0][0] == "How much is Growth?"


# ────────────────────────────────
# Prompt construction
# ────────────────────────────────
class TestPrompt:
    def test_prompt_contains_every_retrieved_chunk(self, store, llm):
        ask_question(store, llm, "How much is Growth?")
        prompt = llm.prompts[0]
        for chunk in CHUNKS[:3]:
            assert chunk in prompt

    def test_prompt_contains_the_question_and_template(self, store, llm):
        ask_question(store, llm, "How much is Growth?")
        prompt = llm.prompts[0]
        assert "Client question: How much is Growth?" in prompt
        assert PROMPT_TEMPLATE.split("\n")[0] in prompt

    def test_llm_is_called_exactly_once(self, store, llm):
        ask_question(store, llm, "How much is Growth?")
        assert len(llm.prompts) == 1


# ────────────────────────────────
# Answer handling and edge cases
# ────────────────────────────────
class TestAnswerHandling:
    def test_answer_is_the_generated_text(self, store, llm):
        result = ask_question(store, llm, "How much is Growth?")
        assert result["answer"] == "The Growth package costs $5,500 per month."

    def test_answer_is_stripped(self, store):
        result = ask_question(store, FakeLLM("  padded answer \n"), "How much is Growth?")
        assert result["answer"] == "padded answer"

    def test_blank_generation_falls_back_to_no_answer(self, store):
        result = ask_question(store, FakeLLM("   "), "How much is Growth?")
        assert result["answer"] == NO_ANSWER

    @pytest.mark.parametrize("question", ["", "   ", "\n\t"])
    def test_empty_question_raises(self, store, llm, question):
        with pytest.raises(ValueError):
            ask_question(store, llm, question)
        assert llm.prompts == []

    def test_no_retrieved_chunks_skips_the_llm(self, llm):
        result = ask_question(FakeVectorStore(chunks=[]), llm, "Anything?")
        assert result == {"answer": NO_ANSWER, "sources": []}
        assert llm.prompts == []


# ────────────────────────────────
# Output formatting
# ────────────────────────────────
class TestFormatResult:
    def test_numbers_sources_and_shows_answer(self):
        text = format_result({"answer": "$5,500/month.", "sources": ["a chunk", "another"]})
        assert "1. a chunk" in text
        assert "2. another" in text
        assert "💬 Answer: $5,500/month." in text

    def test_long_sources_are_truncated_to_one_line(self):
        text = format_result({"answer": "ok", "sources": ["word " * 200]}, preview_chars=40)
        source_line = [ln for ln in text.splitlines() if ln.startswith("  1.")][0]
        assert source_line.endswith("...")
        assert len(source_line) < 60

    def test_newlines_in_a_chunk_do_not_break_the_layout(self):
        text = format_result({"answer": "ok", "sources": ["line one\nline two"]})
        assert "  1. line one line two" in text


# ────────────────────────────────
# CLI behaviour
# ────────────────────────────────
@pytest.fixture
def stub_session(monkeypatch, store, llm):
    """Make main() use the fakes instead of building real models."""
    monkeypatch.setattr(pipeline, "_load_documents", lambda data_dir: store)
    monkeypatch.setattr(pipeline, "get_llm", lambda: llm)
    return store, llm


class TestCLI:
    def test_query_flag_answers_once_and_exits(self, stub_session, capsys):
        assert main(["--query", "How much is Growth?"]) == 0
        out = capsys.readouterr().out
        assert "📄 Sources:" in out
        assert "The Growth package costs $5,500 per month." in out

    def test_query_flag_passes_k_through(self, stub_session, capsys):
        store, _ = stub_session
        main(["--query", "How much is Growth?", "-k", "1"])
        assert store.calls[0][1] == 1

    @pytest.mark.parametrize("command", ["quit", "QUIT", "exit"])
    def test_loop_exits_on_quit(self, stub_session, monkeypatch, capsys, command):
        monkeypatch.setattr("builtins.input", lambda _: command)
        assert main([]) == 0
        assert "Goodbye!" in capsys.readouterr().out

    def test_loop_answers_then_quits(self, stub_session, monkeypatch, capsys):
        replies = iter(["How much is Growth?", "quit"])
        monkeypatch.setattr("builtins.input", lambda _: next(replies))
        assert main([]) == 0
        assert "The Growth package costs $5,500 per month." in capsys.readouterr().out

    def test_loop_reprompts_on_empty_input(self, stub_session, monkeypatch, capsys):
        replies = iter(["", "   ", "quit"])
        monkeypatch.setattr("builtins.input", lambda _: next(replies))
        assert main([]) == 0
        out = capsys.readouterr().out
        assert out.count("Please type a question") == 2

    def test_loop_survives_a_failing_question(self, stub_session, monkeypatch, capsys):
        store, _ = stub_session

        def boom(query, k=3):
            raise RuntimeError("index unavailable")

        monkeypatch.setattr(store, "similarity_search", boom)
        replies = iter(["anything", "quit"])
        monkeypatch.setattr("builtins.input", lambda _: next(replies))
        assert main([]) == 0
        assert "index unavailable" in capsys.readouterr().out

    def test_ctrl_d_exits_cleanly(self, stub_session, monkeypatch, capsys):
        def eof(_):
            raise EOFError

        monkeypatch.setattr("builtins.input", eof)
        assert main([]) == 0
        assert "Goodbye!" in capsys.readouterr().out

    def test_missing_data_dir_reports_error(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(pipeline, "get_llm", lambda: FakeLLM())
        assert main(["--data-dir", str(tmp_path / "nope"), "--query", "hi"]) == 1
        assert "Data directory not found" in capsys.readouterr().out

    def test_data_dir_without_documents_reports_error(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(pipeline, "get_llm", lambda: FakeLLM())
        assert main(["--data-dir", str(tmp_path), "--query", "hi"]) == 1
        assert "No .txt documents found" in capsys.readouterr().out
