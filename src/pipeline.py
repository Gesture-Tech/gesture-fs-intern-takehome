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

import argparse
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base


# ──────────────────────────────────────────────
# Provided: local LLM (no API key needed)
# ──────────────────────────────────────────────
def get_llm():
    """Return a callable local LLM using flan-t5-base.

    Downloads ~1GB on first run, then cached.
    Usage:
        llm = get_llm()
        result = llm("What color is the sky?")
        print(result[0]["generated_text"])  # "blue"
    """
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def generate(prompt):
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
def ask_question(vector_store, llm, question: str) -> dict:
    """Retrieve relevant chunks and generate an answer.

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
        return {
            "answer": "Please ask a question — I didn't receive any text to work with.",
            "sources": [],
        }

    # 1. Pull the top 3 chunks that are semantically closest to the question.
    retrieved_docs = vector_store.similarity_search(question, k=3)
    sources = [doc.page_content for doc in retrieved_docs]

    # 2. Stitch the chunks together into one context block for the prompt.
    context = "\n\n".join(sources)

    # 3. Fill in the template with that context and the client's question.
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    # 4. Run it through the local LLM and pull out the generated text.
    result = llm(prompt)
    answer = result[0]["generated_text"].strip()

    return {"answer": answer, "sources": sources}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def run_repl(vector_store, llm):
    """Interactive question loop. Type 'quit' (or 'exit') to leave."""
    print("Ask me anything about our services, pricing, or process.")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        if not question:
            continue

        result = ask_question(vector_store, llm, question)

        print("Sources:")
        if result["sources"]:
            for i, chunk in enumerate(result["sources"], start=1):
                preview = chunk.strip().replace("\n", " ")
                if len(preview) > 120:
                    preview = preview[:120] + "..."
                print(f"  {i}. {preview}")
        else:
            print("  (none found)")

        print(f"Answer: {result['answer']}\n")


def main():
    """Build the knowledge base + LLM, then either answer a single
    --query and exit, or drop into the interactive loop.
    """
    parser = argparse.ArgumentParser(description="Marketing agency Q&A chatbot")
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Ask a single question and exit, instead of starting the interactive loop.",
    )
    args = parser.parse_args()

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Could not find data directory at {data_dir}")

    vector_store = build_knowledge_base(data_dir)
    llm = get_llm()

    if args.query:
        result = ask_question(vector_store, llm, args.query)
        print("Sources:")
        for i, chunk in enumerate(result["sources"], start=1):
            preview = chunk.strip().replace("\n", " ")
            if len(preview) > 120:
                preview = preview[:120] + "..."
            print(f"  {i}. {preview}")
        print(f"Answer: {result['answer']}")
        return

    run_repl(vector_store, llm)


if __name__ == "__main__":
    main()