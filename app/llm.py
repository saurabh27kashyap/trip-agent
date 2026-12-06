"""Groq client with retry and model fallback.

  outer loop = models   (primary first, then the smaller fallback)
  inner loop = attempts (retry the same model a few times)

Only temporary errors are retried: rate limit (429), server errors (5xx),
timeouts, dropped connections, and a model's malformed tool call. A wrong API
key (401) or a bad request (400) fails the same way every time, so it isn't retried.
"""

import json
import logging
import random
import time

import groq

from app.config import Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Every model and every retry failed."""


_TEMPORARY = (groq.RateLimitError, groq.InternalServerError, groq.APIConnectionError)


def is_retryable(err: Exception) -> bool:
    if isinstance(err, _TEMPORARY):  # APITimeoutError is a subclass of APIConnectionError
        return True
    # A model sometimes writes a broken tool call (Groq: 400 tool_use_failed). A fresh try usually works.
    return isinstance(err, groq.BadRequestError) and "tool_use_failed" in str(err)


MAX_WAIT = 20.0  # longer than this, don't wait: switch to the fallback model


def retry_after(err: Exception) -> float | None:
    """On a 429, Groq says how many seconds to wait."""
    if isinstance(err, groq.RateLimitError):
        value = err.response.headers.get("retry-after")
        return float(value) if value else None
    return None


def wait_seconds(err: Exception, attempt: int) -> float:
    hinted = retry_after(err)
    if hinted is not None:
        return hinted + 0.5
    # Otherwise exponential backoff (1s, 2s, 4s) plus jitter, so clients don't retry in sync.
    return min(2 ** (attempt - 1) + random.uniform(0, 0.5), MAX_WAIT)


class LLM:
    def __init__(self, settings: Settings) -> None:
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set. Copy .env.example to .env and add it.")
        # max_retries=0 turns off the SDK's hidden retries, so retrying happens in one place.
        self._client = groq.Groq(api_key=settings.groq_api_key, max_retries=0, timeout=30)
        self._models = [settings.primary_model, settings.fallback_model]
        self._max_retries = settings.max_retries
        # Circuit breaker: a model that said "wait N seconds" is skipped until then.
        self._paused_until: dict[str, float] = {}

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto"):
        """One model reply (may ask for tools), with retry and fallback.
        tool_choice="none" makes it answer with what it already has."""
        return self._with_retry(self._models, messages=messages, tools=tools, tool_choice=tool_choice,
                                temperature=0.3, reasoning_effort="low")

    def classify(self, system: str, user: str) -> dict:
        """A small yes/no style question answered as JSON. Uses the small model first:
        it's cheaper, and it has its own rate limit, separate from the big model."""
        msg = self._with_retry(list(reversed(self._models)),
                               messages=[{"role": "system", "content": system},
                                         {"role": "user", "content": user}],
                               response_format={"type": "json_object"},
                               temperature=0, reasoning_effort="low")
        try:
            data = json.loads(msg.content or "{}")
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def _with_retry(self, models: list[str], **kwargs):
        last_error: Exception | None = None
        for model in models:
            if time.monotonic() < self._paused_until.get(model, 0):
                continue  # still paused: don't waste a call on it
            for attempt in range(1, self._max_retries + 1):
                try:
                    return self._client.chat.completions.create(model=model, **kwargs).choices[0].message
                except Exception as err:  # noqa: BLE001 - sorted out just below
                    last_error = err
                    if not is_retryable(err):
                        log.error("model=%s permanent error, trying next model: %s", model, err)
                        break
                    delay = wait_seconds(err, attempt)
                    if delay > MAX_WAIT:
                        # e.g. the daily quota is used up: waiting minutes is worse than
                        # answering now with the smaller model. Skip this model until then.
                        self._paused_until[model] = time.monotonic() + delay
                        log.warning("model=%s says wait %.0fs: pausing it, using the next model", model, delay)
                        break
                    log.warning("model=%s attempt %d failed (%s), retrying in %.1fs",
                                model, attempt, type(err).__name__, delay)
                    time.sleep(delay)
        raise LLMError(f"All models failed or are paused. Last error: {last_error}")
