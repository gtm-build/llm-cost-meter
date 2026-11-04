"""One dispatcher for every Claude call in a program, with a cost meter on each call.

Call complete() instead of calling the Anthropic SDK directly. It sends the request, returns a plain
dict and records the tokens in llm_meter, so the cost is visible by feature. It never raises. On
failure it returns None and last_failure_reason() says why, so the caller can use its own fallback.

A backend is a function that makes the call. One ships: `api`, the metered Claude API on an API key.
register_backend() adds another, for example a route through a cloud provider.

The backend tried first is chosen in this order:

  1. the file named by LLM_BACKEND_OVERRIDE_FILE, a JSON object such as {"backend": "api"},
  2. the LLM_BACKEND environment variable,
  3. the default, `api`.

A value that is absent, unreadable or not registered is skipped. Any other registered backends are
then tried as fallbacks.

Settings, all read from the environment:

  ANTHROPIC_API_KEY         : the key for the `api` backend
  LLM_BACKEND               : the name of the backend to try first
  LLM_BACKEND_OVERRIDE_FILE : path of a JSON file that overrides LLM_BACKEND while the program runs
"""
from __future__ import annotations

import json
import os
import sys
import threading

try:
    import llm_meter as _llm_meter  # optional: without it, calls still work and nothing is metered
except Exception:
    _llm_meter = None

TIMEOUT_S = 60.0  # per-call default; pass a smaller timeout where a slow answer is no use
MALFORMED_RETRIES = 2  # extra attempts, for a malformed response only

# Models can decline a request, and the API returns that as a normal response. A decline that comes
# before any output is billed only in these categories, as of 2026-11-04, and the list can change:
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
BILLED_REFUSAL_CATEGORIES = ("bio", "frontier_llm", "reasoning_extraction")

_DEFAULT_BACKEND = "api"

# Every failure is classified, because "no answer" can mean very different things. A malformed
# response from a healthy backend must not read like a missing package.
MALFORMED = "malformed"      # the backend answered, but the response is unusable: retried
UNAVAILABLE = "unavailable"  # no backend could be reached
REFUSED = "refused"          # the backend answered and declined (auth, billing, a safety refusal)
TIMEOUT = "timeout"          # the backend never answered in time

_diag = threading.local()


def _diag_reset() -> None:
    _diag.reasons = []
    _diag.classes = set()


def note_failure(backend: str, kind: str, detail: str) -> None:
    """Record one classified failure for the complete() call running on this thread.

    A backend added with register_backend() calls this before it returns None or (None, usage), so
    the caller can see why. kind is MALFORMED, UNAVAILABLE, REFUSED or TIMEOUT."""
    if not hasattr(_diag, "reasons"):
        _diag_reset()
    _diag.reasons.append(f"{backend}: {kind}: {detail}")
    _diag.classes.add(kind)


def last_failure_reason() -> str:
    """Why the last complete() call on this thread failed, in words, or "" if it did not fail.

    Per thread, because a shared string would mix up the reasons of calls on different threads."""
    return "; ".join(getattr(_diag, "reasons", []) or [])


def last_failure_classes() -> set:
    """The failure kinds seen in the last complete() call on this thread."""
    return set(getattr(_diag, "classes", set()) or set())


def last_failure_was_outage() -> bool:
    """After a None from complete(): True when no model formed a view of this content.

    The line is drawn at MALFORMED. A malformed response means the model read the content and
    answered, and only the envelope failed. Everything else means nobody looked at it. A caller that
    lets an item through during an outage needs this difference, because a malformed response may
    hold a verdict that nobody has been able to read."""
    return MALFORMED not in last_failure_classes()


def _runtime_override() -> str | None:
    """The backend named in the override file, or None if the file is absent or unusable."""
    path = os.environ.get("LLM_BACKEND_OVERRIDE_FILE", "").strip()
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            backend = json.load(f).get("backend")
    except (OSError, ValueError, AttributeError):
        return None
    return backend if backend in _RUNNERS else None


def resolve_backend() -> str:
    """The backend to try first: the override file, then LLM_BACKEND, then the default."""
    override = _runtime_override()
    if override:
        return override
    env_choice = os.environ.get("LLM_BACKEND", "").strip().lower()
    if env_choice in _RUNNERS:
        return env_choice
    return _DEFAULT_BACKEND


_api_client = None
_api_lock = threading.Lock()


def _get_api_client():
    """Build and cache an Anthropic client, or return None if there is no key or no SDK.

    The key is passed in directly, so this route only ever runs on an API key. Zero retries, so a
    transient error reaches the next backend or the caller's fallback straight away."""
    global _api_client
    if _api_client is not None:
        return _api_client
    with _api_lock:
        if _api_client is not None:
            return _api_client
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return None
        try:
            import anthropic
            _api_client = anthropic.Anthropic(api_key=key, timeout=TIMEOUT_S, max_retries=0)
            return _api_client
        except Exception as e:
            print("llm_backend: API client unavailable:", type(e).__name__, file=sys.stderr)
            return None


def _first_text(resp) -> str | None:
    return next((b.text for b in resp.content if b.type == "text"), None)


def _usage_from(resp) -> dict:
    """Turn an API response's usage into the meter's shape. A missing cache field counts as 0.

    The API reports all cache writes in one total and splits them by lifetime in a second object.
    The two lifetimes cost different amounts, so they are kept apart here."""
    u = getattr(resp, "usage", None)
    cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
    cache_write_1h = getattr(getattr(u, "cache_creation", None), "ephemeral_1h_input_tokens", 0) or 0
    return {
        "input_tokens": getattr(u, "input_tokens", 0) or 0,
        "output_tokens": getattr(u, "output_tokens", 0) or 0,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation": max(cache_write - cache_write_1h, 0),
        "cache_creation_1h": cache_write_1h,
    }


def _kind_of_exception(e: Exception) -> str:
    """Classify an SDK exception by its class name, so this module need not import the SDK."""
    name = type(e).__name__
    if name == "APITimeoutError":
        return TIMEOUT
    if name == "APIConnectionError":
        return UNAVAILABLE
    return REFUSED


def _via_api(prompt, *, model, schema, system, max_tokens, cache_system, cache_ttl, timeout):
    """One call on the metered Claude API. The return value follows the backend contract in
    register_backend(), so a response that came back and cannot be used is still metered."""
    client = _get_api_client()
    if client is None:
        note_failure("api", UNAVAILABLE, "no client (ANTHROPIC_API_KEY is not set, or the anthropic "
                                         "package is not installed)")
        return None
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system is not None:
        if cache_system:
            control = {"type": "ephemeral", "ttl": cache_ttl}
            kwargs["system"] = [{"type": "text", "text": system, "cache_control": control}]
        else:
            kwargs["system"] = system
    if schema is not None:
        kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    try:
        resp = client.with_options(timeout=timeout).messages.create(**kwargs)
        usage = _usage_from(resp)
        raw = _first_text(resp)
        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            category = getattr(getattr(resp, "stop_details", None), "category", None)
            note_failure("api", REFUSED, f"the model declined the request (category={category!r})")
            billed = category in BILLED_REFUSAL_CATEGORIES or usage["output_tokens"] > 0
            return (None, usage) if billed else None
        # A cut-off answer looks like a JSON error, which suggests the wrong cause. stop_reason says
        # what happened, so it is read first and the reason names the number to raise.
        if stop == "max_tokens":
            note_failure("api", MALFORMED, f"response truncated at max_tokens={max_tokens} "
                                           f"({len(raw or '')} chars returned); raise max_tokens "
                                           f"or ask for a shorter answer")
            return None, usage
        if not raw:
            note_failure("api", MALFORMED, f"empty response (stop_reason={stop!r})")
            return None, usage
        if schema is None:
            return {"text": raw}, usage
        try:
            return json.loads(raw), usage
        except ValueError as e:
            note_failure("api", MALFORMED, f"JSON parse failed after {len(raw)} chars "
                                           f"(stop_reason={stop!r}): {e}")
            return None, usage
    except Exception as e:
        print("llm_backend._via_api failed:", type(e).__name__, "|", e, file=sys.stderr)
        note_failure("api", _kind_of_exception(e), f"{type(e).__name__}: {e}")
        return None


_RUNNERS = {"api": _via_api}


def register_backend(name: str, runner) -> None:
    """Add a backend. LLM_BACKEND or the override file can then select it by name.

    runner is called as runner(prompt, model=, schema=, system=, max_tokens=, cache_system=,
    cache_ttl=, timeout=) and returns one of:

      (result, usage) : success. result is a dict, usage is in llm_meter.record()'s shape.
      (None, usage)   : a response came back and cannot be used, but it was billed, so it is metered.
      None            : no billed response. Say why with note_failure().

    The meter prices every backend at Anthropic API rates. Where a route bills at other rates, the
    report is the API-rate figure for that route, not its bill."""
    _RUNNERS[name] = runner


def _meter(feature, backend, model, usage) -> None:
    """Record one billed response. Wrapped so a meter failure can never reach the caller."""
    if _llm_meter is None:
        return
    try:
        _llm_meter.record(feature, backend, model, usage)
    except Exception:
        pass


def complete(prompt, *, model, schema=None, system=None, max_tokens=1024, cache_system=False,
             cache_ttl="5m", feature="other", timeout=TIMEOUT_S, retries=None):
    """Send one call through the selected backend.

      prompt       : the user message text.
      model        : the Claude model ID, for example claude-haiku-5-5.
      schema       : optional JSON schema. With it, the result is the parsed object. Without it, the
                     result is {"text": <model text>}.
      system       : optional system prompt.
      max_tokens   : the output cap for this call.
      cache_system : cache the system prompt, so a stable prompt costs less on repeat calls.
      cache_ttl    : "5m" or "1h". The two lifetimes have different write prices.
      feature      : a short label for the cost report, for example summarize, classify or extract.
      timeout      : the wall-clock limit for this call, in seconds.
      retries      : extra attempts after a malformed response. Defaults to MALFORMED_RETRIES.

    Returns the result dict, or None when every backend failed. Never raises. After a None, the
    reason is on this thread: see last_failure_reason()."""
    _diag_reset()
    primary = resolve_backend()
    order = [primary] + [b for b in _RUNNERS if b != primary]
    attempts = 1 + (MALFORMED_RETRIES if retries is None else max(0, int(retries)))
    for attempt in range(attempts):
        before = len(_diag.reasons)
        for backend in order:
            try:
                out = _RUNNERS[backend](
                    prompt, model=model, schema=schema, system=system, max_tokens=max_tokens,
                    cache_system=cache_system, cache_ttl=cache_ttl, timeout=timeout,
                )
            except Exception as e:
                note_failure(backend, REFUSED, f"{type(e).__name__}: {e}")
                out = None
            if out is None:
                continue
            result, usage = out
            _meter(feature, backend, model, usage)
            if result is not None:
                return result
        # Retry only a broken envelope, because there the question was never really answered. A
        # refusal, a timeout or a missing package is a real answer, and asking again only burns the
        # clock. The test is on this attempt's failures alone, or one early malformed response
        # would keep a dead backend spinning for every attempt that is left.
        this_attempt = _diag.reasons[before:]
        if attempt == attempts - 1 or not any(f": {MALFORMED}: " in r for r in this_attempt):
            break
        note_failure("complete", "retry",
                     f"attempt {attempt + 1} of {attempts} produced a malformed response; retrying")
    return None


def available() -> bool:
    """True when the `api` backend can make a call: a key is set and the SDK imports. No network."""
    return _get_api_client() is not None
