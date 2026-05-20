# router.py
"""
Provider router — dispatches to Groq, OpenRouter, or SiliconFlow
based on the user's chosen tier, with per-provider fallback.

Fallback chain for text tiers
------------------------------
groq-backed tiers    → try Groq → fall back to OpenRouter (free_complex)
openrouter-backed    → try OpenRouter → fall back to Groq smart

Vision / image-gen are always SiliconFlow — no fallback needed there.
"""

import logging
from models import ModelEntry, resolve_tier, VISION_MODEL, IMAGE_GEN_MODEL, TIER_MAP
import silicon
import groq_provider
import openrouter_provider

logger = logging.getLogger(__name__)


async def _call_provider(entry: ModelEntry, messages: list, stream: bool):
    provider = entry.provider
    model    = entry.model
    logger.info("dispatch | provider=%s model=%s stream=%s", provider, model, stream)

    if provider == "groq":
        result = groq_provider.groq_chat(model, messages, stream)
    elif provider == "openrouter":
        result = openrouter_provider.openrouter_chat(model, messages, stream)
    elif provider == "silicon":
        result = silicon.silicon_chat(model, messages, stream)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    if stream:
        return _safe_stream(result, provider, model)
    else:
        resolved = await result
        return resolved, provider, model


async def _safe_stream(gen, provider: str, model: str):
    logger.debug("streaming | provider=%s model=%s", provider, model)
    async for chunk in gen:
        yield chunk


def _provider_available(provider: str) -> bool:
    if provider == "groq":        return groq_provider.is_available()
    if provider == "openrouter":  return openrouter_provider.is_available()
    if provider == "silicon":     return silicon.is_available()
    return False


def _build_fallback_chain(primary: ModelEntry) -> list[ModelEntry]:
    chain = [primary]
    if primary.provider == "groq":
        if openrouter_provider.is_available():
            chain.append(TIER_MAP["free_complex"])
    elif primary.provider == "openrouter":
        if groq_provider.is_available():
            chain.append(TIER_MAP["smart"])
    return chain


# ---------------------------------------------------------------------------
# Public: route_text_chat
# ---------------------------------------------------------------------------

async def route_text_chat(
    messages: list,
    tier: str | None,
    stream: bool,
    tier_config: dict | None = None,
    system_prompt: str | None = None,
):
    """
    Route a text chat request.
    tier_config: live DB override {tier_key: model_id} — from db.get_tier_config()
    system_prompt: from db app_config — prepended to messages if set
    """
    if system_prompt:
        messages = [{"role": "system", "content": system_prompt}] + [
            m for m in messages if m.get("role") != "system"
        ]

    primary = resolve_tier(tier, tier_config)
    chain   = _build_fallback_chain(primary)

    last_exc = None
    for entry in chain:
        if not _provider_available(entry.provider):
            logger.warning("skip | provider=%s not available", entry.provider)
            continue
        try:
            return await _call_provider(entry, messages, stream)
        except Exception as exc:
            logger.warning("failed | provider=%s model=%s error=%s", entry.provider, entry.model, exc)
            last_exc = exc

    raise last_exc or RuntimeError("All providers failed.")


# ---------------------------------------------------------------------------
# Public: route_vision_chat
# ---------------------------------------------------------------------------

async def route_vision_chat(messages: list, stream: bool):
    from models import ModelEntry as ME
    entry = ME(provider="silicon", model=VISION_MODEL, label="Vision", note="")
    logger.info("vision | model=%s stream=%s", VISION_MODEL, stream)
    return await _call_provider(entry, messages, stream)


# ---------------------------------------------------------------------------
# Public: route_image_gen
# ---------------------------------------------------------------------------

async def route_image_gen(prompt: str, style: str = None):
    logger.info("image_gen | model=%s", IMAGE_GEN_MODEL)
    result = await silicon.silicon_image(prompt, style)
    return result, "silicon", IMAGE_GEN_MODEL
