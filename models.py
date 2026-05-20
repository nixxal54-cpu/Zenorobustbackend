# models.py
"""
Single source of truth for every model the backend uses.

Tier hierarchy (weakest → strongest):
  lite          — fast, lightweight, great for short Q&A
  smart         — balanced speed + quality (default)
  free_complex  — large free model for complex tasks
  most_complex  — thinking/reasoning model, best quality

Each tier entry contains:
  provider  — which provider module to call
  model     — exact model string the provider API expects
  label     — human-readable name (returned in API responses)
  note      — one-line description shown on /models endpoint

Vision and image-gen are fixed to SiliconFlow regardless of tier.

IMPORTANT: These are compile-time DEFAULTS only.
At runtime, the backend reads tier→model mappings from PostgreSQL
(via db.py → get_tier_config). Admin UI writes to that table.
The DB values override these defaults once the DB is seeded.
"""

from dataclasses import dataclass
from typing import Literal

Provider = Literal["groq", "openrouter", "silicon"]


@dataclass(frozen=True)
class ModelEntry:
    provider: Provider
    model: str
    label: str
    note: str


# ---------------------------------------------------------------------------
# Default Tier → model mapping  (written to DB on first boot)
# ---------------------------------------------------------------------------
TIER_MAP: dict[str, ModelEntry] = {
    "lite": ModelEntry(
        provider="groq",
        model="llama-3.1-8b-instant",
        label="Lite",
        note="Fastest responses, great for simple questions and quick tasks.",
    ),
    "smart": ModelEntry(
        provider="groq",
        model="llama-3.3-70b-versatile",
        label="Smart",
        note="Balanced speed and quality. Best for most everyday tasks.",
    ),
    "free_complex": ModelEntry(
        provider="openrouter",
        model="nvidia/nemotron-3-super-120b-a12b:free",
        label="Free Complex",
        note="120B parameter model — handles complex reasoning and long context for free.",
    ),
    "most_complex": ModelEntry(
        provider="openrouter",
        model="arcee-ai/trinity-large-thinking:free",
        label="Most Complex",
        note="Thinking model with chain-of-thought reasoning. Best quality on the free tier.",
    ),
}

DEFAULT_TIER = "smart"

# ---------------------------------------------------------------------------
# All available models that can be assigned to any tier via Admin UI
# Keys are used as dropdown values; entries describe the model.
# ---------------------------------------------------------------------------
AVAILABLE_MODELS: dict[str, ModelEntry] = {
    # ── Groq ──────────────────────────────────────────────────────────────
    "llama-3.1-8b-instant": ModelEntry(
        provider="groq",
        model="llama-3.1-8b-instant",
        label="Llama 3.1 8B (Groq)",
        note="Ultra-fast Llama 3.1 8B via Groq. Best Lite option.",
    ),
    "llama-3.3-70b-versatile": ModelEntry(
        provider="groq",
        model="llama-3.3-70b-versatile",
        label="Llama 3.3 70B (Groq)",
        note="Groq's flagship — fast 70B model for balanced tasks.",
    ),
    "openai/gpt-oss-20b": ModelEntry(
        provider="groq",
        model="openai/gpt-oss-20b",
        label="GPT OSS 20B (Groq)",
        note="OpenAI open-source 20B via Groq. Good mid-tier Lite option.",
    ),
    "openai/gpt-oss-120b": ModelEntry(
        provider="groq",
        model="openai/gpt-oss-120b",
        label="GPT OSS 120B (Groq)",
        note="OpenAI open-source 120B via Groq. Heavy tasks.",
    ),
    # ── OpenRouter (free) ──────────────────────────────────────────────────
    "stepfun/step-3.5-flash:free": ModelEntry(
        provider="openrouter",
        model="stepfun/step-3.5-flash:free",
        label="Step Flash (OpenRouter)",
        note="StepFun fast free model. Good Lite/Smart alternative.",
    ),
    "nvidia/nemotron-3-super-120b-a12b:free": ModelEntry(
        provider="openrouter",
        model="nvidia/nemotron-3-super-120b-a12b:free",
        label="Nvidia Nemotron 120B (OpenRouter)",
        note="NVIDIA 120B — ideal for Free Complex tier.",
    ),
    "arcee-ai/trinity-large-thinking:free": ModelEntry(
        provider="openrouter",
        model="arcee-ai/trinity-large-thinking:free",
        label="Arcee Trinity Thinking (OpenRouter)",
        note="Chain-of-thought reasoning model. Best for Most Complex.",
    ),
    "qwen/qwen3-coder:free": ModelEntry(
        provider="openrouter",
        model="qwen/qwen3-coder:free",
        label="Qwen3 Coder (OpenRouter)",
        note="Coding-specialised Qwen3, free via OpenRouter.",
    ),
    "google/gemma-3-27b-it:free": ModelEntry(
        provider="openrouter",
        model="google/gemma-3-27b-it:free",
        label="Gemma 3 27B (OpenRouter)",
        note="Google Gemma 3 27B instruction-tuned, free.",
    ),
    "meta-llama/llama-3.3-70b-instruct:free": ModelEntry(
        provider="openrouter",
        model="meta-llama/llama-3.3-70b-instruct:free",
        label="Llama 3.3 70B Instruct (OpenRouter)",
        note="Meta Llama 3.3 70B free via OpenRouter.",
    ),
}

# ---------------------------------------------------------------------------
# Vision + image-gen are always SiliconFlow — not user-selectable
# ---------------------------------------------------------------------------
VISION_MODEL     = "qwen/qwen2-vl-72b-instruct"
IMAGE_GEN_MODEL  = "black-forest-labs/FLUX.1-schnell"
SILICON_PROVIDER: Provider = "silicon"


def resolve_tier(tier: str | None, tier_config: dict | None = None) -> ModelEntry:
    """
    Resolve a tier string to a ModelEntry.

    tier_config: dict of {tier_key: model_id_string} from the DB.
                 If provided, it overrides the static TIER_MAP defaults.
    Falls back to DEFAULT_TIER if tier is None, empty, or unrecognised.
    """
    import logging
    log = logging.getLogger(__name__)

    key = (tier or DEFAULT_TIER).lower().strip()
    if key not in TIER_MAP:
        log.warning("Unknown tier '%s', falling back to '%s'", key, DEFAULT_TIER)
        key = DEFAULT_TIER

    # DB override: admin set a custom model for this tier
    if tier_config and key in tier_config:
        model_id = tier_config[key]
        if model_id in AVAILABLE_MODELS:
            return AVAILABLE_MODELS[model_id]
        log.warning("DB tier model '%s' not in AVAILABLE_MODELS, using default", model_id)

    return TIER_MAP[key]


def all_tiers_info(tier_config: dict | None = None) -> dict:
    """Return serialisable dict of all tiers with current (DB-overridden) values."""
    result = {}
    for key, default_entry in TIER_MAP.items():
        entry = resolve_tier(key, tier_config)
        result[key] = {
            "provider": entry.provider,
            "model":    entry.model,
            "label":    entry.label,
            "note":     entry.note,
        }
    return result


def available_models_info() -> dict:
    """Return all models the admin UI can assign to tiers."""
    return {
        model_id: {
            "provider": e.provider,
            "label":    e.label,
            "note":     e.note,
        }
        for model_id, e in AVAILABLE_MODELS.items()
    }
