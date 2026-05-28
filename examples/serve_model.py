#!/usr/bin/env python3
"""Example: Serve a model via HTTP."""

from tensorforge.inference.engine import InferenceEngine
from tensorforge.serving.app import create_app
import uvicorn

engine = InferenceEngine(
    model_name="meta-llama/Llama-3-8B",
    device_id=0,
    dtype="float16",
)
app = create_app(engine, cors_origins=["*"])
uvicorn.run(app, host="0.0.0.0", port=8000)
