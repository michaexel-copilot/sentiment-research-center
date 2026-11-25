"""LLM access, concurrent requests, usage logging.

Two providers (`llm.provider` in settings.yaml):
- "claude": your Claude subscription, through the Claude Code CLI in headless mode (`claude -p` with a JSON
  schema). No API key; the CLI must be installed and logged in with your claude.ai account.
- "openrouter": OpenRouter's OpenAI-compatible Chat Completions API (needs OPENROUTER_API_KEY).

Every stage builds `{custom_id: params}` request dicts with `structured_params()` and calls `run()`. The result is
`{custom_id: parsed JSON}`. Requests that fail, are refused or get truncated are missing from it, and callers treat
them as unscored.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import openai
import pandas as pd

from .. import config
from ..storage import db
from ..timeutil import utcnow

log = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
_client: openai.OpenAI | None = None
RUN_ID = utcnow().strftime("%Y%m%dT%H%M%S")
# Credentials that would make the CLI bill an API account instead of the subscription.
API_CREDENTIAL_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console pop-ups when started from the dashboard


class LLMSetupError(RuntimeError):
    """The configured provider can't be used at all (missing key, CLI not installed or not logged in)."""


def client() -> openai.OpenAI:
    global _client
    if _client is None:
        key = config.env("OPENROUTER_API_KEY")
        if not key:
            raise LLMSetupError("OPENROUTER_API_KEY is not set. Add it to .env, or run with --no-llm.")
        _client = openai.OpenAI(
            base_url=BASE_URL, api_key=key, max_retries=4, timeout=180,
            # Optional OpenRouter attribution headers (shown in their activity log).
            default_headers={"HTTP-Referer": "https://localhost/sentiment-research-center",
                             "X-Title": "Sentiment Research Center"})
    return _client


def claude_cli() -> str | None:
    return shutil.which("claude")


@lru_cache
def check_claude() -> None:
    """Fail fast when the Claude Code CLI is missing or not logged in."""
    exe = claude_cli()
    if not exe:
        raise LLMSetupError("Claude Code CLI not found on PATH. Install it (https://claude.com/claude-code), run "
                            "`claude` once to log in with your Claude subscription, or run with --no-llm.")
    proc = subprocess.run([exe, "auth", "status"], capture_output=True, text=True, encoding="utf-8",
                          env=_claude_env(), timeout=60, creationflags=_NO_WINDOW)
    try:
        status = json.loads(proc.stdout)
    except json.JSONDecodeError:
        status = {}
    if not status.get("loggedIn"):
        raise LLMSetupError("Claude Code is not logged in. Run `claude auth login` with your Claude subscription "
                            "account, or run with --no-llm.")
    if status.get("authMethod") != "claude.ai":
        log.warning("Claude Code is authenticated via %s, not a claude.ai subscription; calls may be billed "
                    "to an API account", status.get("authMethod"))


def available() -> bool:
    """Whether the configured provider looks usable (cheap check, no network)."""
    provider = config.llm_provider()
    if provider == "claude":
        return claude_cli() is not None
    if provider == "openrouter":
        return config.env("OPENROUTER_API_KEY") is not None
    return False


def _claude_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in API_CREDENTIAL_VARS}


def _cost(model: str, usage: Any) -> float:
    """OpenRouter reports the billed USD cost per call (usage.cost); fall back to the configured prices."""
    reported = getattr(usage, "cost", None)
    if reported is not None:
        return float(reported)
    price = config.settings()["llm"]["prices"].get(model)
    if not price:
        return 0.0
    return (usage.prompt_tokens * price["input"] + usage.completion_tokens * price["output"]) / 1e6


def _log_usage(stage: str, model: str, input_tokens: int, output_tokens: int, cache_read: int, cache_write: int,
               cost: float, *, provider: str | None = None, reported_model: str | None = None,
               cli_version: str | None = None) -> None:
    db.upsert_df("llm_usage", pd.DataFrame([{
        "ts": utcnow(), "run_id": RUN_ID, "stage": stage, "model": model, "batch": False,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "cache_read_tokens": cache_read, "cache_write_tokens": cache_write, "cost_usd": cost,
        "reported_model": reported_model, "cli_version": cli_version, "provider": provider,
    }]))


def _log_version(stage: str, phase: str, provider: str, version: str | None) -> None:
    db.upsert_df("llm_cli_versions", pd.DataFrame([{
        "ts": utcnow(), "run_id": RUN_ID, "stage": stage, "phase": phase, "provider": provider, "version": version,
    }]))


_VERSION_RE = re.compile(r"^\d+(?:\.\d+)+[\w.+-]*(?: \([\w .-]{1,40}\))?$")


def _safe(value: Any) -> str:
    """For log output only: control characters and line breaks replaced (the stored value stays unchanged)."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "?", str(value))[:200]


def claude_version() -> str | None:
    """Output of `claude --version` (e.g. "2.1.332 (Claude Code)"), or None (with a warning) if it can't be read."""
    exe = claude_cli()
    if not exe:
        log.warning("claude --version: CLI not found")
        return None
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env=_claude_env(), cwd=tempfile.gettempdir(), timeout=60, creationflags=_NO_WINDOW)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        log.warning("claude --version failed: %s", _safe(exc))
        return None
    lines = (proc.stdout or "").strip().splitlines()
    version = lines[0].strip() if lines else ""
    if proc.returncode != 0 or not version:
        log.warning("claude --version failed (exit %s): %s", proc.returncode, _safe((proc.stderr or "").strip()[-200:]))
        return None
    if len(version) > 100 or not _VERSION_RE.match(version):
        log.warning("claude --version: unexpected output %r", _safe(version))
        return None
    return version


def extract_reported_model(data: Any) -> str | None:
    """Model id the CLI reports: the key(s) of `modelUsage` in the JSON output (verified in B0, CLI 2.1.332).
    Several models are sorted and joined with a comma; None when the field is missing or empty."""
    usage = data.get("modelUsage") if isinstance(data, dict) else None
    if not isinstance(usage, dict) or not usage:
        return None
    return ",".join(sorted(str(k) for k in usage))


FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _parse_text(text: str | None, custom_id: str) -> dict[str, Any] | None:
    text = FENCE_RE.sub("", (text or "").strip())
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        log.warning("request %s returned invalid JSON", custom_id)
        return None


# --- OpenRouter -------------------------------------------------------------------------------------------------

def openrouter_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    """Chat Completions request with a strict JSON-schema response."""
    reasoning = params["reasoning"]
    extra: dict[str, Any] = {
        "usage": {"include": True},  # adds the billed cost to response.usage
        # Only route to providers that honour response_format/json_schema for this model.
        "provider": {"require_parameters": True},
        "reasoning": {"enabled": False} if reasoning == "off" else {"effort": reasoning, "exclude": True},
    }
    return {
        "model": params["model"],
        "max_tokens": params["max_tokens"],
        "messages": [{"role": "system", "content": params["system"]}, {"role": "user", "content": params["user"]}],
        "response_format": {"type": "json_schema", "json_schema": {"name": params["name"], "strict": True,
                                                                   "schema": params["schema"]}},
        "extra_body": extra,
    }


def _parse(response: Any, custom_id: str) -> dict[str, Any] | None:
    if not response.choices:
        log.warning("request %s returned no choices", custom_id)
        return None
    choice = response.choices[0]
    if choice.finish_reason == "length":
        log.warning("request %s hit max_tokens; output dropped", custom_id)
        return None
    if getattr(choice.message, "refusal", None):
        log.warning("request %s refused: %s", custom_id, choice.message.refusal)
        return None
    return _parse_text(choice.message.content, custom_id)


def _one_openrouter(custom_id: str, params: dict[str, Any], stage: str, cli_version: str | None = None,
                    calls: list | None = None) -> dict[str, Any] | None:
    try:
        response = client().chat.completions.create(**openrouter_kwargs(params))
    except openai.BadRequestError as exc:
        log.error("request %s rejected: %s", custom_id, exc.message)
        return None
    except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError,
            openai.APITimeoutError) as exc:
        log.error("request %s failed after retries: %s", custom_id, exc)
        return None
    except openai.APIStatusError as exc:  # 402 no credits, 403 moderation, ...
        log.error("request %s failed (%s): %s", custom_id, exc.status_code, exc.message)
        return None
    usage = response.usage
    if usage is not None:
        details = getattr(usage, "prompt_tokens_details", None)
        _log_usage(stage, params["model"], usage.prompt_tokens, usage.completion_tokens,
                   (getattr(details, "cached_tokens", 0) or 0) if details else 0, 0, _cost(params["model"], usage),
                   provider="openrouter", reported_model=getattr(response, "model", None) or None)
    return _parse(response, custom_id)


# --- Claude subscription via the Claude Code CLI ----------------------------------------------------------------

def claude_command(params: dict[str, Any]) -> list[str]:
    # Opus 5.5 can't turn thinking off; low effort is the closest to "off".
    effort = "low" if params["reasoning"] == "off" else params["reasoning"]
    return [claude_cli() or "claude", "-p", "--output-format", "json",
            "--model", params["model"], "--effort", effort,
            "--system-prompt", params["system"], "--json-schema", json.dumps(params["schema"]),
            # A plain completion: no tools, no MCP servers, no user/project settings or hooks, no saved session.
            "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]


def _one_claude(custom_id: str, params: dict[str, Any], stage: str, cli_version: str | None = None,
                calls: list | None = None) -> dict[str, Any] | None:
    timeout = config.llm().get("timeout", 300)
    requested = params["model"]

    def record(reported: str | None, tokens: tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        # One llm_usage row per call, also for failures (then without tokens and without a reported model).
        # Covered by the subscription, so nothing is billed per call (the CLI's total_cost_usd is a list-price
        # equivalent, not a charge).
        _log_usage(stage, requested, *tokens, 0.0, provider="claude", reported_model=reported,
                   cli_version=cli_version)
        if calls is not None:
            calls.append((requested, reported))

    try:
        # cwd outside the project so no CLAUDE.md is picked up; the prompt goes in on stdin.
        proc = subprocess.run(claude_command(params), input=params["user"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=_claude_env(), cwd=tempfile.gettempdir(),
                              timeout=timeout,
                              creationflags=_NO_WINDOW)
    except subprocess.TimeoutExpired:
        log.error("request %s timed out after %ss", custom_id, timeout)
        record(None)
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        log.error("request %s failed (exit %s): %s", custom_id, proc.returncode,
                  (proc.stderr or proc.stdout).strip()[-500:])
        record(None)
        return None
    if not isinstance(data, dict):
        log.error("request %s failed (exit %s): unexpected JSON output", custom_id, proc.returncode)
        record(None)
        return None
    # Readable JSON (also is_error): tokens from `usage`, reported model from the keys of `modelUsage` (architektur 13.7 L6).
    usage = data.get("usage") or {}
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    if not isinstance(usage, dict) or any(
            isinstance(usage.get(k, 0), bool) or not isinstance(usage.get(k, 0), int) for k in keys):
        log.error("request %s failed (exit %s): unexpected usage field", custom_id, proc.returncode)
        record(None)
        return None
    record(extract_reported_model(data), tuple(usage.get(k, 0) for k in keys))
    if data.get("is_error") or data.get("subtype") != "success":
        log.error("request %s failed (%s): %s", custom_id, data.get("api_error_status") or data.get("subtype"),
                  str(data.get("result", ""))[:500])
        return None
    if data.get("stop_reason") == "refusal":
        log.warning("request %s refused", custom_id)
        return None
    parsed = data.get("structured_output")
    return parsed if isinstance(parsed, dict) else _parse_text(data.get("result"), custom_id)


# --- shared ------------------------------------------------------------------------------------------------------

def _warn_models(stage: str, calls: list[tuple[str, str | None]]) -> None:
    """One summary warning per stage (not per call): reported model differs from the requested one (exact match)
    or is missing. Never aborts the run."""
    missing = sum(1 for _, rep in calls if rep is None)
    other = [rep for req, rep in calls if rep is not None and rep != req]
    if missing or other:
        expected = sorted({req for req, _ in calls})
        log.warning("%s: of %d calls, %d reported a different model (%s; requested: %s) and %d reported no model id",
                    stage, len(calls), len(other),
                    ", ".join(_safe(o) for o in sorted(set(other))) or "-", ", ".join(expected), missing)


def run(requests: dict[str, dict[str, Any]], stage: str) -> dict[str, dict[str, Any]]:
    if not requests:
        return {}
    provider = config.llm_provider()
    # Fail fast on a missing key / CLI instead of once per request.
    version_start: str | None = None
    if provider == "claude":
        check_claude()
        one = _one_claude
        version_start = claude_version()
        _log_version(stage, "start", provider, version_start)
    elif provider == "openrouter":
        client()
        one = _one_openrouter
        log.warning("%s: llm.provider is openrouter, not claude; no CLI version or Claude model id is recorded",
                    stage)
    else:
        raise LLMSetupError(f"unknown llm.provider {provider!r} (expected claude, openrouter or none)")
    workers = config.llm().get("concurrency", 8)
    calls: list[tuple[str, str | None]] = []  # (requested model, reported model) per call
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda kv: (kv[0], one(kv[0], kv[1], stage, version_start, calls)),
                                    requests.items()))
    finally:
        if provider == "claude":
            version_end = claude_version()
            _log_version(stage, "end", provider, version_end)
            if version_end != version_start:
                log.warning("Claude CLI version changed during stage %s: %s -> %s", stage, _safe(version_start),
                            _safe(version_end))
            _warn_models(stage, calls)
    out = {cid: parsed for cid, parsed in results if parsed is not None}
    if len(out) < len(requests):
        log.warning("%s: %d of %d requests failed", stage, len(requests) - len(out), len(requests))
    return out


def structured_params(model: str, reasoning: str, system: str, user: str, schema: dict[str, Any],
                      name: str, max_tokens: int = 8000) -> dict[str, Any]:
    """Provider-neutral request for a JSON-schema response.
    reasoning: 'off' | 'low' | 'medium' | 'high' (OpenRouter's reasoning effort / Claude's effort level)."""
    return {"model": model, "reasoning": reasoning, "system": system, "user": user, "schema": schema,
            "name": name, "max_tokens": max_tokens}
