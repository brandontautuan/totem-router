"""OpenAI-compatible routing endpoint for the Totem Slack worker."""

import argparse
import asyncio
import os
import secrets
import time
from typing import Literal
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .routing import Assignment, ContextTooLong, InvalidDecision, LocalModel

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Message(BaseModel):
    role: Literal["system", "user"]
    content: str


class Completion(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=2)
    stream: Literal[False] = False
    max_tokens: int = Field(default=160, ge=1, le=256)


def create_app(backend: LocalModel, name: str = "totem-router", api_key: str | None = None):
    app = FastAPI(title="Totem Router")
    inference_lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": name}

    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        if api_key and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {api_key}".encode()
        ):
            raise HTTPException(401, "A valid bearer token is required.")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 262144:
                raise HTTPException(413, "Request body exceeds 256 KiB.")
            body.extend(chunk)
        try:
            chat = Completion.model_validate_json(body)
            roles = [m.role for m in chat.messages]
            if roles not in (["user"], ["system", "user"]):
                raise ValueError("Expected one routing request.")
            assignment = Assignment.model_validate_json(chat.messages[-1].content)
        except ValueError:
            raise HTTPException(422, "Expected a routing task and a valid candidate roster.") from None
        if chat.model != name:
            raise HTTPException(404, "Unknown served model.")
        async with inference_lock:
            try:
                decision = await run_in_threadpool(backend.decide, assignment, chat.max_tokens)
            except ContextTooLong as exc:
                raise HTTPException(422, str(exc)) from None
            except InvalidDecision as exc:
                raise HTTPException(502, str(exc)) from None
        return {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": name,
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": decision.model_dump_json()},
            }],
        }

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve an agent router on your own hardware.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face checkpoint or local path")
    parser.add_argument("--adapter", help="Optional PEFT adapter for the selected base model")
    parser.add_argument("--served-model-name", default="totem-router")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    backend = LocalModel(args.model, args.device, args.adapter)
    app = create_app(backend, args.served_model_name, os.environ.get("TOTEM_SLACK_QWEN_API_KEY"))
    uvicorn.run(app, host=args.host, port=args.port, limit_concurrency=32)
