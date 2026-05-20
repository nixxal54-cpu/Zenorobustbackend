# openrouter_provider.py
"""
OpenRouter provider — OpenAI-compatible API.
"""

import os
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

API_KEY  = os.getenv("OPENROUTER_API_KEY")
SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://zenoai.app")
APP_NAME = os.getenv("OPENROUTER_APP_NAME", "ZenoAI")
BASE_CHAT = "https://openrouter.ai/api/v1/chat/completions"


def is_available() -> bool:
    return bool(API_KEY)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": SITE_URL,
        "X-Title": APP_NAME,
    }


async def openrouter_chat(model: str, messages: list, stream: bool = False):
    """
    stream=True  → async-generator yielding SSE text chunks
    stream=False → coroutine returning full JSON response dict
    """
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    if stream:
        return _openrouter_stream(model, messages)
    else:
        return await _openrouter_sync(model, messages)


async def _openrouter_sync(model: str, messages: list) -> dict:
    payload = {"model": model, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(BASE_CHAT, json=payload, headers=_headers())
        resp.raise_for_status()
        return resp.json()


async def _openrouter_stream(model: str, messages: list):
    payload = {"model": model, "messages": messages, "stream": True}
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("POST", BASE_CHAT, json=payload, headers=_headers()) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_text():
                yield chunk
