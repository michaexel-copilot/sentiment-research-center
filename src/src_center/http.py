"""Shared HTTP layer: one session, retries, per-host rate limiting, TTL file cache, circuit breaker."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config

log = logging.getLogger(__name__)


def _coingecko_interval() -> float:
    """Interval for api.coingecko.com, evaluated per call from the same source as the access type."""
    from .universe import builders  # lazy: builders imports this module
    return 2.2 if builders.coingecko_access() == "demo" else 6.5


# Minimum seconds between requests per host (free-tier friendly). A value may be a callable returning seconds.
HOST_INTERVALS = {
    # keyless CoinGecko allows ~10 calls/min; a free demo key (COINGECKO_DEMO_API_KEY) allows 30/min
    "pro-api.coingecko.com": 0.5,
    "api.coingecko.com": _coingecko_interval,
    "oauth.reddit.com": 0.7,
    "api.bsky.app": 0.5,
    "news.google.com": 1.0,
    "api.stocktwits.com": 1.5,
    "finnhub.io": 1.1,
    "en.wikipedia.org": 0.5,
}

_session: requests.Session | None = None
_host_locks: dict[str, threading.Lock] = {}
_host_last: dict[str, float] = {}
_failures: dict[str, int] = {}
_global_lock = threading.Lock()
BREAKER_THRESHOLD = 4


class SourceUnavailable(RuntimeError):
    pass


_SECRET_NAME = re.compile(r"key|token|secret|password|auth", re.I)
_SECRET_QUERY = re.compile(r"([?&][^=&\s]*(?:key|token|secret|password|auth)[^=&\s]*=)[^&\s]+", re.I)
MIN_SECRET_LEN = 8
MAX_MESSAGE = 200
MAX_BODY = 120


def _clean(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = "".join(ch for ch in text if ch.isprintable())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _error_detail(resp: requests.Response | None, secrets: Iterable[str] = ()) -> str:
    """Error code and message from an error response body, for the log. Never raises.

    Secrets are redacted before the text is shortened, so a mirrored key cannot survive as a fragment.
    """
    secrets = list(secrets)
    try:
        if resp is None:
            return ""
        try:
            data = resp.json()
        except ValueError:
            body = _clean(_redact(resp.text or "", secrets), MAX_BODY)
            return f'body="{body}"' if body else ""
        if not isinstance(data, dict):
            return ""
        status = data.get("status") if isinstance(data.get("status"), dict) else {}
        code = next((v for v in (data.get("error_code"), status.get("error_code")) if v is not None), None)
        message = next((v for v in (status.get("error_message"), data.get("error_message"), data.get("error"),
                                    data.get("message")) if isinstance(v, str) and v.strip()), None)
        parts = []
        if code is not None and isinstance(code, (int, str)):
            parts.append(f"error_code={_clean(str(code), 20)}")
        if message:
            parts.append(f'message="{_clean(_redact(message, secrets), MAX_MESSAGE)}"')
        return " ".join(parts)
    except Exception:  # noqa: BLE001 - a log helper must never mask the real error
        return ""


def _redact(text: str, secrets: Iterable[str]) -> str:
    """Replace secret values (>= 8 chars) and values of secret-looking query parameters by <redacted>."""
    values = {s.strip() for s in secrets if isinstance(s, str) and len(s.strip()) >= MIN_SECRET_LEN}
    # longest first: a secret that is a substring of another must not leave a remainder of the longer one
    for value in sorted(values, key=len, reverse=True):
        for variant in sorted({value, quote(value, safe=""), quote(value), quote_plus(value)}, key=len, reverse=True):
            text = text.replace(variant, "<redacted>")
    return _SECRET_QUERY.sub(r"\g<1><redacted>", text)


def _secrets(headers: dict | None, params: dict | None, extra: Iterable[str] = ()) -> list[str]:
    """Values to redact: header values, params with secret-looking names, explicit extras, known env secrets.

    The env secrets also catch a secret passed under any parameter name (e.g. sig=<key>).
    """
    values = [str(v) for v in (headers or {}).values()]
    values += [str(v) for k, v in (params or {}).items() if _SECRET_NAME.search(str(k))]
    values += [str(v) for v in extra]
    return values + _known_secrets()


# Credential variables the project reads (config.py, universe/builders.py, ingest/texts.py, nlp/llm.py, .env.example).
# REDDIT_CLIENT_ID is an identifier, not a secret, and is left out on purpose.
KNOWN_SECRET_VARS = frozenset({
    "OPENROUTER_API_KEY", "FINNHUB_API_KEY", "COINGECKO_DEMO_API_KEY", "COINGECKO_PRO_API_KEY",
    "REDDIT_CLIENT_SECRET", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
})
# Unambiguous suffixes for further credential variables (a substring such as "AUTH" in SSH_AUTH_SOCK does not count).
_SECRET_VAR_SUFFIX = re.compile(r"_(API_KEY|TOKEN|SECRET|PASSWORD)$")


def _known_secrets() -> list[str]:
    """Values of the credential environment variables: the allowlist plus names ending in _API_KEY/_TOKEN/_SECRET/_PASSWORD."""
    return [v for k, v in os.environ.items()
            if (k.upper() in KNOWN_SECRET_VARS or _SECRET_VAR_SUFFIX.search(k.upper())) and len(v.strip()) >= MIN_SECRET_LEN]


class RedactLogFilter(logging.Filter):
    """Redacts known secrets and secret-looking query values from urllib3 log records (message and args).

    urllib3 logs 'Retrying ... : /path?token=...' at WARNING, which bypasses the redaction in `get`.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.name.startswith("urllib3"):
            return True
        try:
            msg = record.getMessage()
            redacted = _redact(msg, _known_secrets())
            if redacted != msg:
                record.msg, record.args = redacted, None
        except Exception:  # noqa: BLE001 - a log filter must never break logging
            record.msg, record.args = "<log message withheld: redaction failed>", None
        return True


def install_log_redaction() -> None:
    """Attach the filter to urllib3.connectionpool and all root handlers (idempotent). Call after logging setup.

    A logger filter only sees records created on that very logger, not those of child loggers. The root handlers
    therefore cover every other urllib3.* logger (e.g. urllib3.util.retry); a filter on the parent "urllib3" would do nothing.
    """
    targets: list[logging.Filterer] = [logging.getLogger("urllib3.connectionpool")]
    targets += logging.getLogger().handlers
    for target in targets:
        if not any(isinstance(f, RedactLogFilter) for f in target.filters):
            target.addFilter(RedactLogFilter())


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        s.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        s.headers.update({"User-Agent": config.user_agent()})
        _session = s
    return _session


def _throttle(host: str) -> None:
    interval = HOST_INTERVALS.get(host, 0.2)
    if callable(interval):
        interval = interval()
    with _global_lock:
        lock = _host_locks.setdefault(host, threading.Lock())
    with lock:
        wait = _host_last.get(host, 0) + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _host_last[host] = time.monotonic()


def _cache_file(url: str, params: dict | None) -> Path:
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    d = config.path("cache") / "http"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def get(url: str, params: dict | None = None, headers: dict | None = None, ttl: float = 0,
        as_json: bool = True, timeout: float = 20, secrets: Iterable[str] = ()) -> Any:
    """GET with throttling and optional TTL cache (seconds). Raises SourceUnavailable when the host's breaker is open.

    Keys belong in headers. `secrets` lists further values to redact from error messages (e.g. a signature
    passed under a parameter name the redaction does not recognise).
    """
    extra_secrets = list(secrets)
    host = urlparse(url).netloc
    if _failures.get(host, 0) >= BREAKER_THRESHOLD:
        raise SourceUnavailable(f"{host} disabled for this run after repeated failures")

    cache_path = _cache_file(url, params) if ttl else None
    if cache_path and cache_path.exists() and time.time() - cache_path.stat().st_mtime < ttl:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return payload["data"]

    _throttle(host)
    try:
        resp = session().get(url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        _failures[host] = _failures.get(host, 0) + 1
        to_redact = _secrets(headers, params, extra_secrets)
        msg = f"GET {url} failed: {exc}"
        if detail := _error_detail(getattr(exc, "response", None), to_redact):
            msg += f" [{detail}]"
        # from None: the original HTTPError text carries the full URL (with query) into DEBUG tracebacks
        raise SourceUnavailable(_redact(msg, to_redact)) from None
    if as_json:
        try:
            data = resp.json()
        except ValueError as exc:  # HTML block/captcha pages served with status 200
            _failures[host] = _failures.get(host, 0) + 1
            raise SourceUnavailable(_redact(f"GET {url} returned non-JSON ({resp.headers.get('content-type')})",
                                            _secrets(headers, params, extra_secrets))) from exc
    else:
        data = resp.text
    _failures[host] = 0
    if cache_path:
        cache_path.write_text(json.dumps({"url": url, "data": data}), encoding="utf-8")
    return data


def reset_breakers() -> None:
    _failures.clear()
