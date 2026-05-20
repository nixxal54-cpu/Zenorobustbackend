# db.py
"""
PostgreSQL persistence layer for ZenoAI Backend v3.

Tables
------
sessions   — chat sessions (id, created_at)
messages   — per-session history (id, session_id, role, content, timestamp)
metrics    — per-request telemetry (id, timestamp, session_id, model_used,
             latency_ms, fallback_triggered, tokens, status, error_msg)
app_config — single-row JSON blob for runtime config (system_prompt, etc.)
tier_config — one row per tier: which model is currently assigned

On first boot, all tables are created and seeded with defaults if empty.
"""

import asyncpg
import json
import uuid
import time
import logging
import os

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None

DATABASE_URL = os.getenv("DATABASE_URL", "")


# ---------------------------------------------------------------------------
# Pool lifecycle
# ---------------------------------------------------------------------------

async def init_db():
    global _pool
    if not DATABASE_URL:
        log.warning("DATABASE_URL not set — DB features disabled.")
        return

    _pool = await asyncpg.create_pool(
        DATABASE_URL,
        min_size=1,
        max_size=10,
        ssl="require",
    )
    async with _pool.acquire() as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at REAL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                role TEXT,
                content TEXT,
                timestamp REAL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                id TEXT PRIMARY KEY,
                timestamp REAL,
                session_id TEXT,
                model_used TEXT,
                latency_ms REAL,
                fallback_triggered INTEGER,
                tokens REAL,
                status TEXT,
                error_msg TEXT
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS app_config (
                id INTEGER PRIMARY KEY,
                config_data JSONB
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS tier_config (
                tier TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                updated_at REAL
            )
        """)

    await _seed_defaults()
    log.info("Database initialised.")


async def _seed_defaults():
    """Write default values on first boot (skip if rows already exist)."""
    from models import TIER_MAP, DEFAULT_TIER

    async with _pool.acquire() as db:
        # app_config
        existing = await db.fetchval("SELECT COUNT(*) FROM app_config WHERE id = 1")
        if existing == 0:
            default_cfg = {
                "system_prompt": "You are ZenoAI, a helpful and capable AI assistant.",
                "max_tokens": 1024,
                "memory_window": 20,
            }
            await db.execute(
                "INSERT INTO app_config (id, config_data) VALUES (1, $1)",
                json.dumps(default_cfg),
            )

        # tier_config — one row per tier
        for tier_key, entry in TIER_MAP.items():
            exists = await db.fetchval(
                "SELECT COUNT(*) FROM tier_config WHERE tier = $1", tier_key
            )
            if exists == 0:
                await db.execute(
                    "INSERT INTO tier_config (tier, model_id, updated_at) VALUES ($1, $2, $3)",
                    tier_key, entry.model, time.time(),
                )


def _db_available() -> bool:
    return _pool is not None


# ---------------------------------------------------------------------------
# app_config
# ---------------------------------------------------------------------------

async def get_app_config() -> dict:
    if not _db_available():
        return {"system_prompt": "You are ZenoAI.", "max_tokens": 1024, "memory_window": 20}
    async with _pool.acquire() as db:
        row = await db.fetchval("SELECT config_data FROM app_config WHERE id = 1")
        cfg = json.loads(row) if isinstance(row, str) else row
        return cfg or {}


async def update_app_config(new_config: dict):
    if not _db_available():
        return
    async with _pool.acquire() as db:
        await db.execute(
            "UPDATE app_config SET config_data = $1 WHERE id = 1",
            json.dumps(new_config),
        )


# ---------------------------------------------------------------------------
# tier_config  (what the Admin UI reads/writes)
# ---------------------------------------------------------------------------

async def get_tier_config() -> dict:
    """Returns {tier_key: model_id} — e.g. {"lite": "llama-3.1-8b-instant", ...}"""
    if not _db_available():
        return {}
    async with _pool.acquire() as db:
        rows = await db.fetch("SELECT tier, model_id FROM tier_config")
        return {r["tier"]: r["model_id"] for r in rows}


async def update_tier(tier: str, model_id: str):
    """Admin UI calls this to reassign a tier to a different model."""
    if not _db_available():
        return
    from models import AVAILABLE_MODELS
    if model_id not in AVAILABLE_MODELS:
        raise ValueError(f"Model '{model_id}' is not in AVAILABLE_MODELS")
    async with _pool.acquire() as db:
        await db.execute(
            """
            INSERT INTO tier_config (tier, model_id, updated_at)
            VALUES ($1, $2, $3)
            ON CONFLICT (tier) DO UPDATE
            SET model_id = EXCLUDED.model_id, updated_at = EXCLUDED.updated_at
            """,
            tier, model_id, time.time(),
        )


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------

async def create_session() -> str:
    sid = str(uuid.uuid4())
    if _db_available():
        async with _pool.acquire() as db:
            await db.execute(
                "INSERT INTO sessions (id, created_at) VALUES ($1, $2)", sid, time.time()
            )
    return sid


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------

async def save_message(session_id: str, role: str, content: str):
    if not _db_available():
        return
    async with _pool.acquire() as db:
        await db.execute(
            "INSERT INTO messages (id, session_id, role, content, timestamp) VALUES ($1,$2,$3,$4,$5)",
            str(uuid.uuid4()), session_id, role, content, time.time(),
        )


async def get_memory(session_id: str, limit: int) -> list:
    if not _db_available():
        return []
    async with _pool.acquire() as db:
        rows = await db.fetch(
            "SELECT role, content FROM messages WHERE session_id = $1 ORDER BY timestamp DESC LIMIT $2",
            session_id, limit,
        )
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

async def log_metric(
    session_id: str, model: str, latency: float,
    fallback: bool, tokens: int, status: str, error: str = ""
):
    if not _db_available():
        return
    async with _pool.acquire() as db:
        await db.execute(
            """
            INSERT INTO metrics
              (id, timestamp, session_id, model_used, latency_ms, fallback_triggered, tokens, status, error_msg)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            """,
            str(uuid.uuid4()), time.time(), session_id, model,
            latency, int(fallback), tokens, status, error,
        )


async def get_stats() -> dict:
    if not _db_available():
        return {"req_last_hour": 0, "avg_latency": 0, "fallback_count": 0, "model_distribution": []}
    async with _pool.acquire() as db:
        row = await db.fetchrow(
            "SELECT COUNT(*) as count, AVG(latency_ms) as avg_lat, SUM(fallback_triggered) as fallbacks "
            "FROM metrics WHERE timestamp > $1",
            time.time() - 3600,
        )
        rows = await db.fetch(
            "SELECT model_used, COUNT(*) as c FROM metrics GROUP BY model_used ORDER BY c DESC"
        )
        return {
            "req_last_hour": row["count"] or 0,
            "avg_latency": round(row["avg_lat"] or 0, 2),
            "fallback_count": row["fallbacks"] or 0,
            "model_distribution": [{"model": r["model_used"], "count": r["c"]} for r in rows],
        }


async def get_live_requests() -> list:
    if not _db_available():
        return []
    async with _pool.acquire() as db:
        rows = await db.fetch(
            "SELECT id, timestamp, session_id, model_used, latency_ms, fallback_triggered, status "
            "FROM metrics ORDER BY timestamp DESC LIMIT 20"
        )
        return [
            {
                "id": r["id"], "time": r["timestamp"], "session": r["session_id"],
                "model": r["model_used"], "latency": r["latency_ms"],
                "fallback": bool(r["fallback_triggered"]), "status": r["status"],
            }
            for r in rows
        ]
