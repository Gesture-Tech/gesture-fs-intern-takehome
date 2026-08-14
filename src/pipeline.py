import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base
from typing import Dict, List, Any, Callable
from langchain_community.vectorstores import FAISS


# ──────────────────────────────────────────────
# Provided: local LLM (no API key needed)
# ──────────────────────────────────────────────
def get_llm() -> Callable:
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
def ask_question(vector_store: FAISS, llm: Callable, question: str) -> dict[str, Any]:
    docs = vector_store.similarity_search(question,k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    result = llm(prompt)

    answer = result[0]["generated_text"]

    sources = [doc.page_content for doc in docs]
    return {"answer": answer, "sources": sources}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def main() -> None:
    import sys
    
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    
    print("Loading knowledge base...")
    vector_store = build_knowledge_base(data_dir)
    
    print("Loading model...")
    llm = get_llm()
    print("Ready.\n")
    
    # Check for --query argument
    if len(sys.argv) > 1 and sys.argv[1] == "--query":
        if len(sys.argv) < 3:
            print("Usage: python3 -m src.pipeline --query 'your question'")
            return
        
        question = " ".join(sys.argv[2:])
        result = ask_question(vector_store, llm, question)
        
        print("\nSources:")
        for i, source in enumerate(result["sources"], 1):
            print(f"  {i}. {source[:100]}...")
        
        print(f"\nA: {result['answer']}\n")
        return
    
    # Interactive mode
    while True:
        try:
            question = input("Q: ").strip()
        except KeyboardInterrupt:
            print("\nbye")
            break
        
        if not question:
            continue
        
        if question == "quit":
            break
        
        result = ask_question(vector_store, llm, question)
        
        print("\nSources:")
        for i, source in enumerate(result["sources"], 1):
            print(f"  {i}. {source[:100]}...")
        
        print(f"\nA: {result['answer']}\n")


if __name__ == "__main__":
    main()