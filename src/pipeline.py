"""Document Q&A pipeline for the take-home assessment."""

import argparse
import contextlib
import io
import os
from collections.abc import Callable
from typing import Any

# Prevent model-library setup noise from cluttering the chat interface.
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.cli_ui import GestureChatUI
from src.knowledge_base import build_knowledge_base

LLMResponse = list[dict[str, str]]
LLMCallable = Callable[[str], LLMResponse]


def get_llm() -> LLMCallable:
    """Return a callable local LLM using flan-t5-base."""
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def generate(prompt: str) -> LLMResponse:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(**inputs, max_new_tokens=150)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return [{"generated_text": text}]

    return generate


PROMPT_TEMPLATE = """You are a helpful assistant for a marketing agency. Use the following context to answer the client's question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Client question: {question}

Answer:"""


def ask_question(vector_store: Any, llm: LLMCallable, question: str) -> dict[str, Any]:
    """Retrieve three relevant chunks, then generate a grounded answer."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    docs = vector_store.similarity_search(question.strip(), k=3)
    sources = [doc.page_content for doc in docs]
    context = "\n\n".join(sources)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question.strip())
    result = llm(prompt)

    try:
        answer = result[0]["generated_text"]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("LLM returned an unexpected response") from exc

    return {"answer": answer.strip(), "sources": sources}


def validate_data_dir(data_dir: str) -> None:
    """Fail early with a clear message when the required knowledge base is missing."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Knowledge-base directory not found: {data_dir}")


def main() -> None:
    """Run the interactive Q&A loop or answer a single CLI query."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    parser = argparse.ArgumentParser(description="Ask questions about the agency knowledge base")
    parser.add_argument("--query", help="answer one question and exit")
    args = parser.parse_args()
    try:
        validate_data_dir(data_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    # The optional terminal UI lives in cli_ui.py so the core assessment logic
    # above remains focused on retrieval, prompting, and answer generation.
    ui = GestureChatUI()
    ui.welcome()

    # The supplied helper prints developer setup details. Hide them here so the
    # candidate-facing chat experience remains focused and easy to follow.
    with contextlib.redirect_stdout(io.StringIO()):
        vector_store = build_knowledge_base(data_dir)
        llm = get_llm()
    ui.ready()

    last_sources: list[str] = []

    def answer_question(question: str, reveal_sources: bool = False) -> None:
        nonlocal last_sources
        with ui.thinking():
            result = ask_question(vector_store, llm, question)
        last_sources = result["sources"]
        ui.answer(result["answer"], len(last_sources))
        if reveal_sources:
            ui.sources(last_sources)

    if args.query is not None:
        if not args.query.strip():
            parser.error("--query must not be empty")
        answer_question(args.query, reveal_sources=True)
        return

    while True:
        try:
            question = ui.prompt()
        except (EOFError, KeyboardInterrupt):
            ui.goodbye()
            break

        command = question.lower()
        if command in {"quit", "/quit"}:
            ui.goodbye()
            break
        if command in {"sources", "/sources"}:
            ui.sources(last_sources)
            continue
        if command in {"back", "/back"}:
            # /back is a UI navigation command, not a question for the RAG system.
            ui.ready()
            continue
        if command in {"help", "/help"}:
            ui.help()
            continue
        if not question:
            ui.help()
            continue
        answer_question(question)


if __name__ == "__main__":
    main()
