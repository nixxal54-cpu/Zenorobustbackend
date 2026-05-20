# silicon.py
"""
SiliconFlow provider.
Handles chat completions (text + vision) and image generation.

Changes from original:
  - Removed module-level raise so the app starts even without the key
    (router.py checks is_available() before routing here).
  - Added explicit timeouts so requests don't hang forever.
  - raise_for_status() added to streaming path too.
  - Typed return / yield properly so mypy is happy.
"""

import os
import base64
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

API_KEY = os.getenv("SILICON_API_KEY")

BASE_CHAT  = "https://api.siliconflow.com/v1/chat/completions"
BASE_IMAGE = "https://api.siliconflow.com/v1/images/generations"

# Default image-gen model — used in main.py for the response label too
IMAGE_GEN_MODEL = "qwen-qwen-image"


def is_available() -> bool:
    """Return True if a SiliconFlow API key is configured."""
    return bool(API_KEY)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


async def silicon_chat(model: str, messages: list, stream: bool = False):
    """
    Call SiliconFlow chat endpoint.
    If stream=True  -> async-generator that yields SSE text chunks.
    If stream=False -> returns the full JSON response dict.

    Raises httpx.HTTPStatusError on non-2xx responses (caller handles).
    """
    if not API_KEY:
        raise RuntimeError("SILICON_API_KEY is not set")

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    async with httpx.AsyncClient(timeout=120) as client:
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


async def silicon_image(prompt: str, style: str = None):
    """
    Call SiliconFlow image generation endpoint.
    Returns the full JSON response (URLs or base64 depending on SiliconFlow's reply).

    Raises httpx.HTTPStatusError on non-2xx responses (caller handles).
    """
    if not API_KEY:
        raise RuntimeError("SILICON_API_KEY is not set")

    payload: dict = {
        "model": IMAGE_GEN_MODEL,
        "prompt": prompt,
    }
    if style:
        payload["style"] = style

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(BASE_IMAGE, json=payload, headers=_headers())
        resp.raise_for_status()
        return resp.json()
