"""FastAPI application."""

import time, uuid, logging
from typing import Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
_engine = None

class GenReq(BaseModel):
    prompt: str
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = 0.9
    stop: Optional[list] = None

class GenResp(BaseModel):
    text: str
    tokens: int
    latency_ms: float
    tokens_per_second: float

class ChatMsg(BaseModel):
    role: str
    content: str

class ChatReq(BaseModel):
    model: str = "default"
    messages: list[ChatMsg]
    max_tokens: int = 512
    temperature: float = 0.7

@asynccontextmanager
async def lifespan(app):
    if _engine: _engine.load()
    yield
    if _engine: _engine.unload()

def create_app(engine, cors_origins=None):
    global _engine
    _engine = engine
    app = FastAPI(title="TensorForge", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=cors_origins or ["*"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.post("/v1/completions")
    async def completions(req: GenReq):
        if not _engine or not _engine._loaded:
            raise HTTPException(503, "Model not loaded")
        r = _engine.generate(req.prompt, req.max_tokens, req.temperature, req.top_p, stop=req.stop)
        return {"text": r.text, "tokens": r.tokens, "latency_ms": r.latency_ms,
                "tokens_per_second": r.tps}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatReq):
        if not _engine or not _engine._loaded:
            raise HTTPException(503, "Model not loaded")
        prompt = "\n".join(f"<|{m.role}|>\n{m.content}" for m in req.messages) + "\n<|assistant|>"
        r = _engine.generate(prompt, req.max_tokens, req.temperature)
        return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion",
                "created": int(time.time()), "model": req.model,
                "choices": [{"message": {"role": "assistant", "content": r.text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(prompt)//4, "completion_tokens": r.tokens,
                          "total_tokens": len(prompt)//4 + r.tokens}}

    @app.get("/health")
    async def health():
        return {"status": "ok", "loaded": _engine._loaded if _engine else False}

    @app.get("/stats")
    async def stats():
        return _engine.stats if _engine else {}

    return app
