# openrouter_provider.py
"""
OpenRouter provider — OpenAI-compatible API.
Used for free large models that Groq doesn't offer.

Models routed here:
  stepfun/step-3.5-flash:free         — fast free model
  arcee-ai/trinity-large-thinking:free — thinking / most complex
  nvidia/nemotron-3-super-120b-a12b:free — free complex 120B
  qwen/qwen3-coder:free               — coding specialised

OpenRouter requires the HTTP-Referer and X-Title headers for rate-limit
tracking on free models — without them requests get throttled hard.
Set OPENROUTER_SITE_URL and OPENROUTER_APP_NAME in your env (optional but recommended).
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
        "HTTP-Referer": SITE_URL,   # required by OpenRouter for free models
        "X-Title": APP_NAME,        # shown in OpenRouter dashboard
    }


async def openrouter_chat(model: str, messages: list, stream: bool = False):
    """
    Call OpenRouter chat endpoint.
    If stream=True  -> async-generator that yields SSE text chunks.
    If stream=False -> returns the full JSON response dict.

    Raises httpx.HTTPStatusError on non-2xx (caller handles + falls back).
    """
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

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
