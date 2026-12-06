"""HTTP API.

POST /chat    {"session_id": "abc", "message": "3 days in Manali from tomorrow"}
GET  /health
"""

import logging
from collections import OrderedDict

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.agent import TripAgent
from app.config import get_settings
from app.guardrails import RateLimiter, Rejected
from app.llm import LLM, LLMError
from app.session import new_agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
for noisy in ("httpx", "httpcore", "groq"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("api")

app = FastAPI(title="Trip Planner Agent")
settings = get_settings()
llm = LLM(settings)
limiter = RateLimiter(settings.rate_limit_per_minute)

# One agent (with its short-term memory) per session, in memory. The oldest
# session is dropped past 500. With several servers this would move to Redis.
sessions: OrderedDict[str, TripAgent] = OrderedDict()
MAX_SESSIONS = 500


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., max_length=500)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
def chat(body: ChatRequest, request: Request) -> dict:
    if body.session_id not in sessions:
        sessions[body.session_id] = new_agent(settings, llm)
        if len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
    agent = sessions[body.session_id]
    agent.tools.used.clear()
    try:
        limiter.check(request.client.host if request.client else "unknown")
        answer = agent.reply(body.message)
    except Rejected as err:
        raise HTTPException(err.status_code, err.message)
    except LLMError:
        log.exception("LLM unavailable")
        raise HTTPException(503, "The language model is unavailable. Try again shortly.")
    except Exception:
        log.exception("Unexpected failure")
        raise HTTPException(500, "Something went wrong. Please try again.")  # no internals leaked
    plan = agent.tools.last_plan
    return {"reply": answer, "tools_used": list(agent.tools.used),
            "plan_file": str(plan) if plan else None}
