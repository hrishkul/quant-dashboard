# Quant OS

This is a small FastAPI app for talking through portfolio and market questions. The interesting bit is a single LLM that only answers by calling tools—LangGraph wires up the usual ReAct loop (`agents/llm_agent.py`). Under that sits a registry of Python tools: GS Quant when you have credentials, 13F fund helpers, plots, live quotes, that sort of thing. There’s also a Streamlit UI if you don’t want to hit the API by hand. Config comes from the environment (pydantic-settings); copy `.env.example` to `.env` and fill it in.

We used to expose a separate “multi-agent” graph that routed to specialist nodes. That path is gone from the product API: `POST /api/chat/orchestrator` now returns 410 and points you at `/api/chat` or the `/api/gsq/*` routes. The old orchestrator code is still in the repo for tests. What actually ships is one conversational agent, not a committee of sub-agents.

One rule we keep: the model doesn’t do arithmetic on returns or vol itself. Numbers come back from tools and the quant/data code.

Rough flow: Streamlit (or any client) → FastAPI → the conversational agent + tool registry → quant engine and data layer. MCP endpoints live under `mcp_server/` if you want to plug in external clients.

**What you need:** Python 3.11 matches the Dockerfile. For chat you need an OpenAI key. FRED and GS Quant keys are optional but unlock macro series and session-backed analytics.

**Run it locally**

```bash
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# put OPENAI_API_KEY in .env

python -m pytest tests/ -v
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Swagger is at http://localhost:8000/docs.

**Docker**

```bash
docker compose up -d --build
```

UI defaults to 8501; if that’s busy, `HOST_UI_PORT=8502 docker compose up -d --build`. API stays on 8000 unless you override `HOST_API_PORT`. Compose pins the container on a private bridge (`172.29.0.0/24`) so the service keeps a stable address on your machine—that’s local Docker networking, not something exposed to the internet. Cache and logs usually map to `.cache`, `logs`, and `nb_service/logs`.

**Where things live:** `main.py` and `config.py` are the app shell. The chat agent is `agents/llm_agent.py`. Tools are registered under `tools/`; numerics in `quant_engine/`, ingestion and cache in `data/`. The legacy graph pieces are `agents/orchestrator.py` and `agents/specialized.py`. Tests are in `tests/`.

**Env vars that matter:** `OPENAI_API_KEY` for chat. `FRED_API_KEY` and `GS_QUANT_CLIENT_ID` / `GS_QUANT_CLIENT_SECRET` if you use those integrations. Don’t commit `.env`.

GS Quant–related HTTP shortcuts are listed in OpenAPI (`/api/gsq/session`, `timeseries`, `portfolio`, `macro`, etc.). A few older convenience routes intentionally return 410; the code in `main.py` is the source of truth.

**Heads up:** files like `PROJECT_OVERVIEW_*.md` or the Perplexity prompts were written when the story was still “multi-agent LangGraph.” They’re draft or archival. The README above matches what the API actually does today.
