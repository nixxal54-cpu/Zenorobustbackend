# main.py
"""
ZenoAI Backend v3 — tier-aware model routing + PostgreSQL config.

New in v3.1:
  * PostgreSQL via db.py (sessions, messages, metrics, app_config, tier_config)
  * Admin endpoints: /api/admin/* (stats, live requests, app config, tier config)
  * router.py reads live tier_config + system_prompt from DB every request
  * /models endpoint now returns live DB tier assignments
  * /api/admin/tiers  GET/POST — read and update tier→model assignments
  * /api/admin/available-models — list all models admin can choose from
"""

import base64
import json
import logging
import os
import re
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import db
import groq_provider
import openrouter_provider
import silicon
from models import all_tiers_info, available_models_info, resolve_tier
from router import route_image_gen, route_text_chat, route_vision_chat

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config from env
# ---------------------------------------------------------------------------
BOT_DISPLAY_NAME     = os.getenv("BOT_NAME", "ZenoAI")
BOT_API_KEY          = os.getenv("BOT_API_KEY", "")
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
RATE_LIMIT           = os.getenv("RATE_LIMIT", "60/minute")

allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "*")
ORIGINS = (
    [o.strip() for o in allowed_origins_raw.split(",")]
    if allowed_origins_raw != "*"
    else ["*"]
)

# ---------------------------------------------------------------------------
# App + middleware
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address, default_limits=[RATE_LIMIT])

app = FastAPI(title="ZenoAI Backend", version="3.1.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    await db.init_db()
    logger.info("ZenoAI v3.1 started — DB: %s", "connected" if db._db_available() else "disabled")


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------
NAME_REGEX = re.compile(
    r"what('?s| is)? your name|who are you|what do i call you|your name\??",
    re.IGNORECASE,
)
IMAGE_GEN_KEYWORDS = ["generate", "create image", "draw", "make an image", "imagegen", "make picture", "create picture", "render"]
VISION_KEYWORDS    = ["what is in this image", "what is in this photo", "what's in this image", "analyze this image", "describe this image", "what do you see", "what's in the photo", "identify", "recognize"]


def detect_task(text: str) -> str:
    txt = text.lower()
    for kw in IMAGE_GEN_KEYWORDS:
        if kw in txt: return "image_gen"
    for kw in VISION_KEYWORDS:
        if kw in txt: return "vision"
    return "text"


def trim_history(messages: list) -> list:
    return messages[-MAX_HISTORY_MESSAGES:] if len(messages) > MAX_HISTORY_MESSAGES else messages


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def verify_api_key(request: Request):
    if not BOT_API_KEY:
        return
    if request.headers.get("X-API-Key", "") != BOT_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "3.1.0",
        "bot": BOT_DISPLAY_NAME,
        "db": db._db_available(),
        "providers": {
            "silicon":    silicon.is_available(),
            "groq":       groq_provider.is_available(),
            "openrouter": openrouter_provider.is_available(),
        },
    }


# ---------------------------------------------------------------------------
# /providers
# ---------------------------------------------------------------------------
@app.get("/providers")
async def providers():
    return {
        "silicon":    {"available": silicon.is_available(),    "capabilities": ["vision", "image_gen"]},
        "groq":       {"available": groq_provider.is_available(), "capabilities": ["text"], "tiers": ["lite", "smart"]},
        "openrouter": {"available": openrouter_provider.is_available(), "capabilities": ["text"], "tiers": ["free_complex", "most_complex"]},
    }


# ---------------------------------------------------------------------------
# /models  — returns live tier assignments from DB
# ---------------------------------------------------------------------------
@app.get("/models")
async def models_endpoint():
    tier_cfg = await db.get_tier_config()
    return {
        "tiers":   all_tiers_info(tier_cfg),
        "default": "smart",
    }


# ---------------------------------------------------------------------------
# /chat
# ---------------------------------------------------------------------------
@app.post("/chat")
@limiter.limit(RATE_LIMIT)
async def chat_endpoint(
    request: Request,
    image: Optional[UploadFile] = File(default=None),
):
    verify_api_key(request)

    try:
        body = await request.json()
    except Exception:
        form = await request.form()
        body = dict(form)

    user_message: str = body.get("message") or ""
    messages          = body.get("messages") or []
    tier: str         = body.get("tier") or ""
    stream: bool      = bool(body.get("stream", False))
    prompt: str       = body.get("prompt") or ""
    task_override     = body.get("task") or ""
    session_id: str   = body.get("session_id") or ""

    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except Exception:
            messages = [{"role": "user", "content": user_message}] if user_message else []

    messages = trim_history(messages)

    # Load live config from DB
    app_cfg    = await db.get_app_config()
    tier_cfg   = await db.get_tier_config()
    sys_prompt = app_cfg.get("system_prompt", "")

    # Name short-circuit
    check_text = user_message or (
        messages[-1]["content"]
        if messages and isinstance(messages[-1].get("content"), str) else ""
    )
    if check_text and NAME_REGEX.search(check_text):
        return JSONResponse({"model": "internal", "output": f"I am {BOT_DISPLAY_NAME}, your AI assistant."})

    # Determine task
    if task_override in ("vision", "image_gen"):
        task = task_override
    elif image:
        task = "vision"
    elif prompt:
        task = "image_gen" if any(k in prompt.lower() for k in IMAGE_GEN_KEYWORDS) else "text"
    else:
        task = detect_task(user_message)

    logger.info("chat | task=%s tier=%s stream=%s", task, tier or "auto", stream)
    start = time.time()

    # ── IMAGE GENERATION ──────────────────────────────────────────────────
    if task == "image_gen":
        img_prompt = prompt or user_message
        if not img_prompt:
            raise HTTPException(status_code=400, detail="No prompt provided.")
        try:
            result, provider, model = await route_image_gen(img_prompt)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Image generation failed: {exc}")
        return JSONResponse({"provider": provider, "model": model, "task": "image_gen", "result": result})

    # ── VISION ────────────────────────────────────────────────────────────
    if task == "vision":
        user_question    = body.get("question") or user_message or "Please analyze this image."
        composed_content = [{"type": "text", "text": user_question}]
        if image:
            img_bytes  = await image.read()
            image_b64  = base64.b64encode(img_bytes).decode()
            composed_content.append({"type": "image", "image_base64": image_b64})
        vision_messages = [{"role": "user", "content": composed_content}]
        try:
            if stream:
                gen, provider, model = await route_vision_chat(vision_messages, True)
                return StreamingResponse(gen, media_type="text/event-stream",
                                         headers={"X-Provider": provider, "X-Model": model})
            else:
                result, provider, model = await route_vision_chat(vision_messages, False)
                return JSONResponse({"provider": provider, "model": model, "task": "vision", "result": result})
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Vision failed: {exc}")

    # ── TEXT ──────────────────────────────────────────────────────────────
    if not messages:
        if not user_message:
            raise HTTPException(status_code=400, detail="No message provided.")
        messages = [{"role": "user", "content": user_message}]

    resolved = resolve_tier(tier, tier_cfg)
    logger.info("text | tier=%s → provider=%s model=%s", tier or "smart", resolved.provider, resolved.model)

    try:
        if stream:
            gen = await route_text_chat(messages, tier, True, tier_cfg, sys_prompt)
            return StreamingResponse(gen, media_type="text/event-stream")
        else:
            result, provider, model = await route_text_chat(messages, tier, False, tier_cfg, sys_prompt)
            latency = (time.time() - start) * 1000
            tokens  = len(str(result)) // 4
            if session_id:
                await db.save_message(session_id, "user", user_message)
                await db.save_message(session_id, "assistant", str(result))
            await db.log_metric(session_id or "anon", model, latency, False, tokens, "success")
            return JSONResponse({
                "provider": provider,
                "model":    model,
                "tier":     tier or "smart",
                "task":     "text",
                "result":   result,
            })
    except Exception as exc:
        await db.log_metric(session_id or "anon", resolved.model, 0, True, 0, "failed", str(exc))
        raise HTTPException(status_code=502, detail=f"Chat failed: {exc}")


# ---------------------------------------------------------------------------
# Admin endpoints  (mirrors zenoai-main's /api/admin/*)
# ---------------------------------------------------------------------------

@app.get("/api/admin/stats")
async def admin_stats():
    return await db.get_stats()


@app.get("/api/admin/requests/live")
async def admin_live():
    return await db.get_live_requests()


@app.get("/api/admin/config")
async def admin_get_config():
    return await db.get_app_config()


@app.post("/api/admin/config")
async def admin_update_config(request: Request):
    new_cfg = await request.json()
    await db.update_app_config(new_cfg)
    return {"status": "success"}


@app.get("/api/admin/tiers")
async def admin_get_tiers():
    """Returns current tier→model assignments from DB."""
    tier_cfg = await db.get_tier_config()
    return {"tiers": tier_cfg}


@app.post("/api/admin/tiers")
async def admin_update_tiers(request: Request):
    """
    Body: { "tier": "lite", "model_id": "openai/gpt-oss-20b" }
    Updates a single tier's assigned model in DB.
    """
    body = await request.json()
    tier     = body.get("tier", "").strip()
    model_id = body.get("model_id", "").strip()
    if not tier or not model_id:
        raise HTTPException(status_code=400, detail="tier and model_id are required.")
    try:
        await db.update_tier(tier, model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "success", "tier": tier, "model_id": model_id}


@app.get("/api/admin/available-models")
async def admin_available_models():
    """All models that can be assigned to tiers via the Admin UI."""
    return {"models": available_models_info()}


# ---------------------------------------------------------------------------
# Admin UI  (served from admin.html in this directory)
# ---------------------------------------------------------------------------
@app.get("/admin", response_class=HTMLResponse)
async def admin_dashboard():
    html_path = os.path.join(os.path.dirname(__file__), "admin.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()
