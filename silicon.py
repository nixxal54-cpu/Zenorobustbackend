# silicon.py
"""
SiliconFlow provider — chat completions (text + vision) and image generation.
"""

import os
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

API_KEY    = os.getenv("SILICON_API_KEY")
BASE_CHAT  = "https://api.siliconflow.com/v1/chat/completions"
BASE_IMAGE = "https://api.siliconflow.com/v1/images/generations"
IMAGE_GEN_MODEL = "black-forest-labs/FLUX.1-schnell"


def is_available() -> bool:
    return bool(API_KEY)


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


async def silicon_chat(model: str, messages: list, stream: bool = False):
    """
    stream=True  → async-generator yielding SSE text chunks
    stream=False → coroutine returning full JSON response dict
    """
    if not API_KEY:
        raise RuntimeError("SILICON_API_KEY is not set")

    if stream:
        return _silicon_stream(model, messages)
    else:
        return await _silicon_sync(model, messages)


async def _silicon_sync(model: str, messages: list) -> dict:
    payload = {"model": model, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(BASE_CHAT, json=payload, headers=_headers())
        resp.raise_for_status()
        return resp.json()


async def _silicon_stream(model: str, messages: list):
    payload = {"model": model, "messages": messages, "stream": True}
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("POST", BASE_CHAT, json=payload, headers=_headers()) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_text():
                yield chunk


async def silicon_image(prompt: str, style: str = None) -> dict:
    if not API_KEY:
        raise RuntimeError("SILICON_API_KEY is not set")

    payload = {"model": IMAGE_GEN_MODEL, "prompt": prompt}
    if style:
        payload["style"] = style

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(BASE_IMAGE, json=payload, headers=_headers())
        resp.raise_for_status()
        return resp.json()
