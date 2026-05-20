# groq_provider.py
"""
Groq provider — OpenAI-compatible API.
Mirrors silicon.py's function signatures so the router can call either
provider without knowing which one it's talking to.

Groq does NOT support image generation, so groq_image() raises NotImplementedError.
Vision (image input) is also not supported on Groq's chat endpoint for most models,
so vision tasks are always routed to SiliconFlow.

Supported Groq models (fast, free-tier generous):
  - llama-3.3-70b-versatile  -> heavy/deep_reason tasks
  - llama-3.1-8b-instant     -> light/text tasks
"""

import os
import json
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

API_KEY = os.getenv("GROQ_API_KEY")  # Optional — Groq is used only if key is present

BASE_CHAT = "https://api.groq.com/openai/v1/chat/completions"

# Groq model mapping (used by router.py)
GROQ_HEAVY_MODEL = "llama-3.3-70b-versatile"
GROQ_LIGHT_MODEL = "llama-3.1-8b-instant"


def is_available() -> bool:
    """Return True if a Groq API key is configured."""
    return bool(API_KEY)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


async def groq_chat(model: str, messages: list, stream: bool = False):
    """
    Call Groq chat endpoint.
    If stream=True  -> async-generator that yields SSE text chunks.
    If stream=False -> returns the full JSON response dict.

    Raises httpx.HTTPStatusError on non-2xx responses (caller handles).
    """
    if not API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    async with httpx.AsyncClient(timeout=60) as client:
        if stream:
            async with client.stream(
                "POST", BASE_CHAT, json=payload, headers=_headers()
            ) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_text():
                    yield chunk
        else:
            resp = await client.post(BASE_CHAT, json=payload, headers=_headers())
            resp.raise_for_status()
            return resp.json()


async def groq_image(prompt: str, style: str = None):
    """Groq does not support image generation."""
    raise NotImplementedError("Groq does not support image generation. Use SiliconFlow.")
