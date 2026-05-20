# ZenoAI Backend v2

Smart AI router backend built with FastAPI.  
Routes requests across **SiliconFlow** and **Groq** providers based on task type, with automatic fallback.

---

## Architecture

```
POST /chat
    │
    ├── name question?  ──► short-circuit reply (no API call)
    │
    ├── task = image_gen ──► SiliconFlow (image generation)
    │
    ├── task = vision ────► SiliconFlow (qwen3-vl-32b)
    │
    └── task = text / deep_reason
            │
            ├── Groq available? ──► Groq (llama-3.3-70b / llama-3.1-8b)  [fast]
            │                        └─ on failure ──► SiliconFlow fallback
            └── no Groq key ──────► SiliconFlow (qwen3-vl-32b / qwen2.5-vl-32b)
```

---

## Endpoints

| Method | Path        | Description                          |
|--------|-------------|--------------------------------------|
| GET    | `/health`   | Health check (used by Render)        |
| GET    | `/providers`| Shows which providers are configured |
| POST   | `/chat`     | Main chat endpoint                   |

### POST /chat

Accepts **JSON** or **multipart/form-data** (when uploading an image).

| Field      | Type          | Required | Description                                    |
|------------|---------------|----------|------------------------------------------------|
| `message`  | string        | *        | User's text input                              |
| `messages` | list / string | no       | Conversation history `[{role, content}, ...]`  |
| `stream`   | bool          | no       | Enable SSE streaming (default: false)          |
| `prompt`   | string        | no       | Alternate prompt field (image gen)             |
| `task`     | string        | no       | Force task: `text`, `vision`, `image_gen`, `deep_reason` |
| `image`    | file upload   | no       | Image for vision tasks                         |

#### Response (non-streaming)
```json
{
  "provider": "groq",
  "model": "llama-3.3-70b-versatile",
  "task": "text",
  "result": { ...provider response... }
}
```

#### Response (streaming)
Server-Sent Events stream. Response headers include `X-Provider` and `X-Model`.

---

## Setup

### 1. Clone & install

```bash
git clone https://github.com/nishalcode/zenoai-backend
cd zenoai-backend
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# edit .env and add your API keys
```

### 3. Run locally

```bash
uvicorn main:app --reload
```

Open `http://localhost:8000/health` to verify.

---

## Environment Variables

| Variable               | Required | Default      | Description                                 |
|------------------------|----------|--------------|---------------------------------------------|
| `SILICON_API_KEY`      | Yes*     | —            | SiliconFlow API key (vision + image gen)    |
| `GROQ_API_KEY`         | No       | —            | Groq API key (fast text; falls back to SiliconFlow if absent) |
| `BOT_NAME`             | No       | `ZenoAI`     | Display name returned for "who are you?"    |
| `BOT_API_KEY`          | No       | *(disabled)* | Enables `X-API-Key` header auth             |
| `ALLOWED_ORIGINS`      | No       | `*`          | Comma-separated CORS origins                |
| `RATE_LIMIT`           | No       | `60/minute`  | Per-IP rate limit (slowapi format)          |
| `MAX_HISTORY_MESSAGES` | No       | `20`         | Max conversation turns sent to model        |

*At least one of `SILICON_API_KEY` or `GROQ_API_KEY` must be set for text chat to work.  
Vision and image generation always require `SILICON_API_KEY`.

---

## Production Checklist

- [ ] Set `ALLOWED_ORIGINS` to your frontend domain (not `*`)
- [ ] Set `BOT_API_KEY` to a secret and configure your frontend to send `X-API-Key` header
- [ ] Add `GROQ_API_KEY` for fast, free text responses
- [ ] Review `RATE_LIMIT` — 60/minute is conservative; raise for high-traffic apps
- [ ] Set `MAX_HISTORY_MESSAGES` based on your model's context window
