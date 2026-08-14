"""Focused tests for the optional validation and error-handling improvements."""

from types import SimpleNamespace

import pytest

from src.pipeline import ask_question, validate_data_dir


class FakeVectorStore:
    def __init__(self):
        self.query = None
        self.k = None

    def similarity_search(self, query: str, k: int):
        # Save the inputs so the test can check the retrieval contract without
        # loading embeddings or a FAISS index.
        self.query = query
        self.k = k
        return [SimpleNamespace(page_content="Growth costs $5,500/month.")]


def test_ask_question_builds_a_grounded_prompt():
    # This checks the path the model actually depends on: a trimmed query,
    # exactly three retrieval slots, and context included in the prompt.
    vector_store = FakeVectorStore()
    received_prompt = []

    def llm(prompt: str):
        received_prompt.append(prompt)
        return [{"generated_text": "The Growth package costs $5,500 per month."}]

    result = ask_question(vector_store, llm, "  What does Growth cost?  ")

    assert vector_store.query == "What does Growth cost?"
    assert vector_store.k == 3
    assert "Growth costs $5,500/month." in received_prompt[0]
    assert "What does Growth cost?" in received_prompt[0]
    assert result["answer"] == "The Growth package costs $5,500 per month."


def test_ask_question_rejects_empty_questions():
    # Rejecting an empty question here keeps callers from issuing a meaningless
    # similarity search and gives the CLI a clear failure mode.
    with pytest.raises(ValueError, match="must not be empty"):
        ask_question(FakeVectorStore(), lambda _: [], "   ")


def test_ask_question_rejects_malformed_model_responses():
    # A bad model response should fail with an actionable error instead of an
    # IndexError or KeyError leaking through the response layer.
    with pytest.raises(ValueError, match="unexpected response"):
        ask_question(FakeVectorStore(), lambda _: [], "What does Growth cost?")


def test_validate_data_dir_rejects_missing_directory(tmp_path):
    # Catch a missing data folder before the document loader raises a less
    # obvious error while the application is starting.
    with pytest.raises(FileNotFoundError, match="Knowledge-base directory not found"):
        validate_data_dir(str(tmp_path / "missing-data"))
