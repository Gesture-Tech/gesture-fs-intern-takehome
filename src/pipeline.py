"""
Document Q&A Pipeline — YOUR WORK GOES HERE.

The knowledge base (loading, chunking, vector store) is already built
for you in knowledge_base.py. Your job is to:

  1. Retrieve relevant chunks and generate an answer
  2. Wire it up into an interactive CLI

Useful docs:
  - Vector store search: https://python.langchain.com/docs/how_to/vectorstores/
  - HuggingFace pipelines: https://python.langchain.com/docs/integrations/llms/huggingface_pipelines/
"""

import os
import argparse
from typing import Callable, Dict, List, Any

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base


# ──────────────────────────────────────────────
# Provided: local LLM (no API key needed)
# ──────────────────────────────────────────────
def get_llm() -> Callable[[str], List[Dict[str, str]]]:
    """Return a callable local LLM using flan-t5-base.

    Downloads ~1GB on first run, then cached.
    Usage:
        llm = get_llm()
        result = llm("What color is the sky?")
        print(result[0]["generated_text"])  # "blue"
    """
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def generate(prompt: str) -> List[Dict[str, str]]:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(**inputs, max_new_tokens=150)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return [{"generated_text": text}]

    return generate


# ──────────────────────────────────────────────
# Provided: prompt template
# ──────────────────────────────────────────────
PROMPT_TEMPLATE = """You are a helpful assistant for a marketing agency. Use the following context to answer the client's question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Client question: {question}

Answer:"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 1: Implement ask_question
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def ask_question(
    vector_store: Any,
    llm: Callable[[str], List[Dict[str, str]]],
    question: str,
) -> Dict[str, Any]:
    """Retrieve relevant chunks and generate an answer.

    Steps:
      1. Use vector_store.similarity_search(question, k=3) to get
         the top 3 most relevant document chunks.
      2. Combine the chunk text into a single context string.
         (Hint: each chunk has a .page_content attribute)
      3. Format the PROMPT_TEMPLATE with the context and question.
      4. Pass the formatted prompt to llm(...) and extract the
         generated text from the result.

    Args:
        vector_store: FAISS vector store from knowledge_base.py
        llm: Callable from get_llm()
        question: The user's question string

    Returns:
        dict with two keys:
            "answer"  -> str: the generated answer
            "sources" -> list[str]: the chunk texts that were retrieved
    """
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    # 1. Retrieve the 3 most relevant chunks for this question.
    docs = vector_store.similarity_search(question, k=3)
    sources: List[str] = [doc.page_content for doc in docs]

    # 2. Combine retrieved chunks into a single context block.
    context = "\n\n".join(sources)

    # 3. Fill in the prompt template with context + question.
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    # 4. Generate the answer and extract the text from the LLM output.
    result = llm(prompt)
    answer = result[0]["generated_text"].strip()

    return {"answer": answer, "sources": sources}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _print_result(result: Dict[str, Any]) -> None:
    """Pretty-print an ask_question() result to match the README's example output."""
    print("\n📄 Sources:")
    for i, source in enumerate(result["sources"], start=1):
        snippet = " ".join(source.split())  # collapse whitespace/newlines
        if len(snippet) > 220:
            snippet = snippet[:220].rstrip() + "..."
        print(f"  {i}. {snippet}")
    print(f"\n💬 Answer: {result['answer']}\n")


def main():
    """Interactive Q&A loop.

    Steps:
      1. Build the knowledge base using build_knowledge_base()
         with the data/ directory path.
      2. Load the LLM using get_llm().
      3. Start a loop that:
         - Prompts the user for a question with input()
         - Exits if they type "quit"
         - Calls ask_question() with their input
         - Prints the retrieved sources and the answer
    """
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    parser = argparse.ArgumentParser(
        description="Interactive Q&A chatbot for a marketing agency's docs."
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Ask a single question and print the answer, instead of starting the interactive loop.",
    )
    args = parser.parse_args()

    if not os.path.isdir(data_dir):
        print(f" Data directory not found: {data_dir}")
        return

    print(" Building knowledge base and loading the local model "
          "(first run downloads ~1.2GB, then it's cached)...\n")
    try:
        vector_store = build_knowledge_base(data_dir)
        llm = get_llm()
    except Exception as exc:  # model/data loading failure shouldn't crash with a raw traceback
        print(f" Failed to initialize the pipeline: {exc}")
        return

    # --query mode: answer one question and exit (bonus: non-interactive usage)
    if args.query:
        try:
            result = ask_question(vector_store, llm, args.query)
        except ValueError as exc:
            print(f"  {exc}")
            return
        _print_result(result)
        return

    print("💬 Ask a question about our services, pricing, or process.")
    print("   Type 'quit' to exit.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n Goodbye!")
            break

        if question.lower() in ("quit", "exit"):
            print(" Goodbye!")
            break

        if not question:
            print("  Please type a question (or 'quit' to exit).\n")
            continue

        try:
            result = ask_question(vector_store, llm, question)
        except ValueError as exc:
            print(f"  {exc}\n")
            continue

        _print_result(result)


if __name__ == "__main__":
    main()