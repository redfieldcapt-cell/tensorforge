#!/usr/bin/env python3
"""Example: Simple RAG pipeline with TensorForge."""

import requests
from openai import OpenAI

def embed(text: str) -> list:
    """Get embedding from TensorForge (if embedding model loaded)."""
    resp = requests.post("http://localhost:8000/v1/embeddings",
                         json={"input": text, "model": "default"})
    return resp.json()["data"][0]["embedding"]

def rag_query(question: str, context: list[str]) -> str:
    """Simple RAG: inject context and query."""
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    context_str = "\n".join(f"- {c}" for c in context)
    prompt = f"""Answer based on the context below.

Context:
{context_str}

Question: {question}
Answer:"""
    resp = client.completions.create(model="default", prompt=prompt, max_tokens=300)
    return resp.choices[0].text

if __name__ == "__main__":
    docs = [
        "TensorForge is an open-source GPU inference platform.",
        "It supports ROCm and PyTorch for AMD Instinct GPUs.",
        "Features include quantization, streaming, and monitoring.",
    ]
    answer = rag_query("What is TensorForge?", docs)
    print(answer)
