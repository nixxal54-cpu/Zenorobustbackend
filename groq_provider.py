# groq_provider.py
"""
Groq provider — OpenAI-compatible API.
"""

import os
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

API_KEY   = os.getenv("GROQ_API_KEY")
BASE_CHAT = "https://api.groq.com/openai/v1/chat/completions"

GROQ_HEAVY_MODEL = "llama-3.3-70b-versatile"
GROQ_LIGHT_MODEL = "llama-3.1-8b-instant"


def is_available() -> bool:
    return bool(API_KEY)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


async def groq_chat(model: str, messages: list, stream: bool = False):
    """
    stream=True  → async-generator yielding SSE text chunks
    stream=False → coroutine returning full JSON response dict
    """
    if not API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")

    if stream:
        return _groq_stream(model, messages)
    else:
        return await _groq_sync(model, messages)


async def _groq_sync(model: str, messages: list) -> dict:
    payload = {"model": model, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(BASE_CHAT, json=payload, headers=_headers())
        resp.raise_for_status()
        return resp.json()


async def _groq_stream(model: str, messages: list):
    payload = {"model": model, "messages": messages, "stream": True}
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream("POST", BASE_CHAT, json=payload, headers=_headers()) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_text():
                yield chunk


async def groq_image(prompt: str, style: str = None):
    raise NotImplementedError("Groq does not support image generation.")
