#!/usr/bin/env python3
"""Example: Streaming chat completion."""

import requests, json

def stream_chat(prompt):
    resp = requests.post("http://localhost:8000/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.7,
    }, stream=True)
    for line in resp.iter_lines():
        if line:
            data = json.loads(line.decode().lstrip("data: "))
            if "choices" in data:
                print(data["choices"][0]["delta"].get("content", ""), end="", flush=True)

if __name__ == "__main__":
    stream_chat("Explain quantum computing in simple terms")
