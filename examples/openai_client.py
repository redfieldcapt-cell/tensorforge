#!/usr/bin/env python3
"""Example: Use OpenAI Python client with TensorForge."""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

# Completion
response = client.completions.create(
    model="default",
    prompt="The meaning of life is",
    max_tokens=100,
    temperature=0.7,
)
print("Completion:", response.choices[0].text)

# Chat
response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=256,
)
print("Chat:", response.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Tell me a story"}],
    max_tokens=500,
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
