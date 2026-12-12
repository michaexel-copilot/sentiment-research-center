"""CoinGecko access by key type (ADR-001) and error details in SourceUnavailable (ADR-002). Offline, placeholder keys only."""
import logging
import pytest

from src_center import http
from src_center.ingest import context, crypto_meta, prices
from src_center.models import Asset
from src_center.universe import builders

PRO = "CG-test-pro-000000000000000"
DEMO = "CG-test-demo-00000000000000"
NORMAL = "https://api.coingecko.com/api/v3"
PRO_HOST = "https://pro-api.coingecko.com/api/v3"


@pytest.fixture(autouse=True)
def clean_http(monkeypatch):
    http._failures.clear()
    http._host_last.clear()
    for host in list(http.HOST_INTERVALS):
        monkeypatch.setitem(http.HOST_INTERVALS, host, 0)
    monkeypatch.setenv("SRC_LLM_PROVIDER", "none")
    for name in ("COINGECKO_PRO_API_KEY", "COINGECKO_DEMO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    yield
    http._failures.clear()


def _env(monkeypatch, pro=None, demo=None):
    for name, val in (("COINGECKO_PRO_API_KEY", pro), ("COINGECKO_DEMO_API_KEY", demo)):
        if val is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, val)


CASES = [
    # id, pro, demo, expected url prefix, expected headers, expected access
    ("pro", PRO, None, PRO_HOST, {"x-cg-pro-api-key": PRO}, "pro"),
    ("demo", None, DEMO, NORMAL, {"x-cg-demo-api-key": DEMO}, "demo"),
    ("keyless", None, None, NORMAL, {}, "keyless"),
    ("both-pro-wins", PRO, DEMO, PRO_HOST, {"x-cg-pro-api-key": PRO}, "pro"),
    ("empty", "", "", NORMAL, {}, "keyless"),
    ("blank", "  ", " \r", NORMAL, {}, "keyless"),
    ("demo-with-cr", None, DEMO + "\r", NORMAL, {"x-cg-demo-api-key": DEMO}, "demo"),
]


@pytest.mark.parametrize("_id,pro,demo,base,headers,access", CASES, ids=[c[0] for c in CASES])
def test_t1_request_matches_key_type(monkeypatch, _id, pro, demo, base, headers, access):  # noqa: PT019
    _env(monkeypatch, pro, demo)
    url, hdrs = builders.coingecko_request("/ping")
    assert url == base + "/ping"
    assert hdrs == headers
    assert builders.coingecko_access() == access
    assert builders.coingecko_headers() == headers
    assert PRO not in access and DEMO not in access


def test_t1_key_never_in_url(monkeypatch):
    _env(monkeypatch, PRO, DEMO)
    url, _ = builders.coingecko_request("/coins/markets")
    assert PRO not in url and DEMO not in url


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, url, params=None, headers=None, ttl=0, as_json=True, timeout=20):
        self.calls.append((url, dict(headers or {})))
        if url.endswith("/coins/markets"):
            return [{"id": "monero", "current_price": 1.0}]
        if url.endswith("/simple/price"):
            return {"other-coin": {"usd": 2.0}}
        if url.endswith("/search"):
            return {"coins": [{"symbol": "XMR", "name": "Monero", "id": "monero", "market_cap_rank": 20}]}
        if "/market_chart" in url:
            return {"prices": [[1700000000000, 1.0]], "total_volumes": [[1700000000000, 2.0]]}
        if url.endswith("/global"):
            return {"data": {"market_cap_percentage": {"btc": 50.0}, "market_cap_change_percentage_24h_usd": 1.0}}
        raise http.SourceUnavailable("not stubbed")


def _run_calls(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(http, "get", rec)
    prices._coingecko_chart("monero", 3)
    builders.market_snapshot()
    context.crypto_context()
    asset = Asset("XMR", "Monero", "crypto", coingecko_id="monero")
    try:
        crypto_meta.coingecko(asset)
    except (http.SourceUnavailable, AttributeError, KeyError):
        pass  # the stub has no /coins/<id> body; the call itself is what is recorded
    prices._reference_price(asset)
    # a coin missing from /coins/markets falls back to /simple/price
    prices._reference_price(Asset("OTH", "Other", "crypto", coingecko_id="other-coin"))
    builders._excluded_coin_ids()
    builders._adhoc_lookup("XMR", "crypto")  # /search
    return [c for c in rec.calls if "coingecko.com" in c[0]]


def test_t2_call_sites_follow_environment_without_reload(monkeypatch):
    # same process, no importlib.reload: switch the environment between runs
    for other in CASES[:3]:
        _env(monkeypatch, other[1], other[2])
        cg = _run_calls(monkeypatch)
        endpoints = {url.removeprefix(other[3]) for url, _ in cg}
        assert {"/global", "/simple/price", "/search", "/coins/markets", "/coins/monero"} <= endpoints
        assert any("/market_chart" in e for e in endpoints)
        assert sum(1 for url, _ in cg if url.endswith("/coins/markets")) >= 3  # snapshot, reference price, categories
        for url, hdrs in cg:
            assert url.startswith(other[3] + "/")
            assert hdrs == other[4]


def test_t2_no_stale_binding():
    import src_center.ingest.context as ctx
    import src_center.ingest.crypto_meta as meta
    import src_center.ingest.prices as pr
    for mod in (ctx, meta, pr, builders):
        assert not hasattr(mod, "COINGECKO")


# --- ADR-002: error details and redaction -------------------------------------------------------

BODY_10010 = ('{"timestamp":"2026-11-17T12:30:51.231+00:00","error_code":10010,"status":{"error_message":'
              '"If you are using Pro API key, please change your root URL from api.coingecko.com to '
              'pro-api.coingecko.com  Please refer here for more details"}}')


def _response(status, body, url, content_type="application/json"):
    import requests
    r = requests.Response()
    r.status_code = status
    r._content = body.encode()
    r.url = url
    r.reason = {400: "Bad Request", 401: "Unauthorized", 403: "Forbidden"}.get(status, "Error")
    r.headers["content-type"] = content_type
    return r


class StubSession:
    def __init__(self, status=400, body=BODY_10010, content_type="application/json"):
        self.status, self.body, self.content_type = status, body, content_type
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers))
        from urllib.parse import urlencode
        full = url + ("?" + urlencode(params) if params else "")
        return _response(self.status, self.body, full, self.content_type)


def test_t3_400_logs_error_code_without_key(monkeypatch):
    _env(monkeypatch, demo=DEMO)
    stub = StubSession()
    monkeypatch.setattr(http, "session", lambda: stub)
    url, headers = builders.coingecko_request("/ping")
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get(url, headers=headers)
    text = str(ei.value)
    assert "400 Client Error" in text
    assert "error_code=10010" in text
    assert "pro-api.coingecko.com" in text and "If you are using Pro API key" in text
    assert DEMO not in text
    assert ei.value.__cause__ is None and ei.value.__suppress_context__


def test_t3_secret_reflected_in_body_is_redacted(monkeypatch):
    body = '{"error_code": 10002, "status": {"error_message": "Invalid key ' + DEMO + '"}}'
    monkeypatch.setattr(http, "session", lambda: StubSession(401, body))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get(NORMAL + "/ping", headers={"x-cg-demo-api-key": DEMO})
    assert DEMO not in str(ei.value) and "<redacted>" in str(ei.value) and "error_code=10002" in str(ei.value)


def test_t4_crypto_context_logs_error_code_not_key(monkeypatch, caplog):
    _env(monkeypatch, demo=DEMO)
    monkeypatch.setattr(http, "session", lambda: StubSession())
    with caplog.at_level("DEBUG"):
        out = context.crypto_context()
    assert "btc_dominance" not in out
    assert "error_code=10010" in caplog.text
    assert "CoinGecko global unavailable" in caplog.text
    assert DEMO not in caplog.text
    assert all(DEMO not in str(r.exc_info) for r in caplog.records)


def test_t4_access_is_logged_per_refresh(monkeypatch, caplog):
    _env(monkeypatch, pro=PRO)
    monkeypatch.setattr(builders, "crypto_top", lambda: [])
    monkeypatch.setattr(builders, "sp500", lambda: [])
    monkeypatch.setattr(builders, "nasdaq100", lambda: [])
    with caplog.at_level("INFO"):
        builders.refresh(["crypto100"])
    assert "CoinGecko access: pro" in caplog.text
    assert PRO not in caplog.text


def test_t5_error_detail_limits(monkeypatch):
    html = "<html>\n  <body>" + "x" * 500 + "\r\n</body></html>"
    d = http._error_detail(_response(403, html, NORMAL, "text/html"))
    assert d.startswith('body="') and "\n" not in d and "\r" not in d
    assert len(d) <= len('body=""') + http.MAX_BODY and d.endswith('…"')

    nested = '{"status": {"error_code": 429, "error_message": "' + "m" * 500 + '"}}'
    d = http._error_detail(_response(429, nested, NORMAL))
    assert d.startswith("error_code=429 message=\"") and len(d) < 260 and "…" in d

    assert http._error_detail(_response(400, "not json {", NORMAL)) == 'body="not json {"'
    assert http._error_detail(_response(400, "", NORMAL)) == ""
    assert http._error_detail(_response(400, "[1, 2]", NORMAL)) == ""
    assert http._error_detail(_response(400, '{"foo": 1}', NORMAL)) == ""
    assert http._error_detail(_response(400, '{"error": "plain"}', NORMAL)) == 'message="plain"'
    assert http._error_detail(None) == ""

    class Broken:
        def json(self):
            raise RuntimeError("boom")

    assert http._error_detail(Broken()) == ""


def test_t5_error_detail_strips_control_characters():
    d = http._error_detail(_response(400, r'{"error_code": 1, "error": "a\u0000b\nc"}', NORMAL))
    assert d == 'error_code=1 message="ab c"'


def test_t6_query_token_redacted(monkeypatch):
    token = "finnhub-test-token-000000"
    monkeypatch.setattr(http, "session", lambda: StubSession(401, '{"error": "Invalid API key"}'))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://finnhub.io/api/v1/company-news", params={"symbol": "AAPL", "token": token})
    text = str(ei.value)
    assert token not in text and "token=<redacted>" in text and "symbol=AAPL" in text
    assert 'message="Invalid API key"' in text


def test_t6_query_redaction_without_known_secret():
    msg = "GET https://x.test/a?apikey=abc&user=bob&Access_Token=zzz failed"
    out = http._redact(msg, [])
    assert "abc" not in out and "zzz" not in out and "user=bob" in out
    assert http._redact("short usd", ["usd"]) == "short usd"  # < 8 chars are not replaced by value


def test_n1_prefix_secret_does_not_leave_remainder_of_longer_secret():
    short, long_ = "PLATZHALT", "PLATZHALTERabc123"
    for order in ([short, long_], [long_, short]):
        assert http._redact("k=" + long_ + " end", order) == "k=<redacted> end"


def test_n2_env_secrets_by_allowlist_and_suffix_not_by_substring(monkeypatch):
    monkeypatch.setenv("SOME_KEY_MODE", "connection")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")
    monkeypatch.setenv("FINNHUB_API_KEY", "finnhub-placeholder-1")
    monkeypatch.setenv("MY_SERVICE_TOKEN", "token-placeholder-2")
    known = http._known_secrets()
    assert "finnhub-placeholder-1" in known and "token-placeholder-2" in known
    assert "connection" not in known and "/tmp/ssh-agent.sock" not in known
    assert http._redact("Retrying after connection broken: /tmp/ssh-agent.sock", known) ==         "Retrying after connection broken: /tmp/ssh-agent.sock"


def test_n2_allowlist_covers_every_credential_variable_of_the_project():
    for name in ("OPENROUTER_API_KEY", "FINNHUB_API_KEY", "COINGECKO_DEMO_API_KEY", "COINGECKO_PRO_API_KEY",
                 "REDDIT_CLIENT_SECRET", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        assert name in http.KNOWN_SECRET_VARS


def test_t6_non_json_branch_is_redacted(monkeypatch):
    class Page(StubSession):
        def get(self, url, params=None, headers=None, timeout=None):
            return _response(200, "<html>captcha</html>", url, "text/html")

    monkeypatch.setattr(http, "session", lambda: Page())
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://x.test/a?api_key=secretvalue123&h=headersecret1", params={"api_key": "secretvalue123"},
                 headers={"X-Auth": "headersecret1", "X-Echo": "x"})
    text = str(ei.value)
    assert "non-JSON" in text
    assert "secretvalue123" not in text and "headersecret1" not in text


def test_failure_counter_and_breaker_unchanged(monkeypatch):
    monkeypatch.setattr(http, "session", lambda: StubSession())
    for _ in range(http.BREAKER_THRESHOLD):
        with pytest.raises(http.SourceUnavailable):
            http.get(NORMAL + "/ping")
    with pytest.raises(http.SourceUnavailable, match="disabled for this run"):
        http.get(NORMAL + "/ping")


# --- S1: urllib3 retry warnings must not carry secrets into the log -----------------------------

FINN = "finnhub-test-token-000000"
RETRY_URL = f"/api/v1/company-news?symbol=AAPL&token={FINN}"


def test_s1_filter_redacts_message_and_args():
    flt = http.RedactLogFilter()
    rec = logging.LogRecord("urllib3.connectionpool", logging.WARNING, __file__, 1,
                            "Retrying (%r) after connection broken by '%r': %s", ("Retry(total=2)", "Timeout()", RETRY_URL), None)
    assert flt.filter(rec) is True
    text = rec.getMessage()
    assert FINN not in text and "token=<redacted>" in text and "symbol=AAPL" in text


def test_s1_filter_redacts_known_env_secret_without_query_name(monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_API_KEY", "envsecret-000000")
    rec = logging.LogRecord("urllib3.connectionpool", logging.WARNING, __file__, 1, "path %s", ("/x?sig=envsecret-000000",), None)
    http.RedactLogFilter().filter(rec)
    assert "envsecret-000000" not in rec.getMessage()


def test_s1_filter_leaves_other_loggers_alone():
    rec = logging.LogRecord("src_center.other", logging.INFO, __file__, 1, "x?token=%s", ("abcdefgh12345",), None)
    http.RedactLogFilter().filter(rec)
    assert rec.getMessage() == "x?token=abcdefgh12345"


@pytest.fixture
def restore_logging():
    """Undo what install_log_redaction/cli._setup leave behind: filters and levels of loggers and root handlers."""
    names = ("urllib3", "urllib3.connectionpool", "yfinance", "peewee", "matplotlib", "httpx", "httpx2", "openai")
    root = logging.getLogger()
    loggers = [logging.getLogger(n) for n in names]
    levels = [lg.level for lg in loggers]
    filters = {id(t): (t, list(t.filters)) for t in loggers + [root] + root.handlers}
    handlers = list(root.handlers)
    root_level = root.level
    yield
    for h in list(root.handlers):
        if h not in handlers:
            root.removeHandler(h)
    for t, saved in filters.values():
        t.filters[:] = saved
    for lg, lvl in zip(loggers, levels):
        lg.setLevel(lvl)
    root.setLevel(root_level)


def test_s1_installed_filter_protects_urllib3_logger(caplog, restore_logging):
    http.install_log_redaction()
    http.install_log_redaction()  # idempotent
    pool = logging.getLogger("urllib3.connectionpool")
    assert sum(isinstance(f, http.RedactLogFilter) for f in pool.filters) == 1
    with caplog.at_level("WARNING"):
        pool.warning("Retrying (%r) after connection broken by '%r': %s", "Retry(total=2)", "Timeout()", RETRY_URL)
    assert "Retrying" in caplog.text and FINN not in caplog.text and "token=<redacted>" in caplog.text


def test_s1_cli_setup_installs_filter(monkeypatch, restore_logging):
    from src_center import cli
    monkeypatch.setenv("SRC_LLM_PROVIDER", "none")
    cli._setup(False, False)
    assert any(isinstance(f, http.RedactLogFilter) for f in logging.getLogger("urllib3.connectionpool").filters)


def test_s1_real_connection_error_retry_lines_carry_no_secret(monkeypatch, caplog, restore_logging):
    """Real urllib3 retries against a closed local port: the placeholder must not appear in any log line or the error."""
    import socket
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    import requests
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # closed again on leaving the block: nothing listens
    secret = "retry-probe-secret-000000"
    s = requests.Session()
    s.mount("http://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=0, allowed_methods=("GET",))))
    monkeypatch.setattr(http, "session", lambda: s)
    http.install_log_redaction()
    with caplog.at_level("DEBUG", logger="urllib3"):
        with pytest.raises(http.SourceUnavailable) as ei:
            http.get(f"http://127.0.0.1:{port}/api?symbol=AAPL&token={secret}", timeout=1)
    retry_lines = [r.getMessage() for r in caplog.records if "Retrying" in r.getMessage()]
    assert len(retry_lines) == 2
    assert all(secret not in line and "token=<redacted>" in line for line in retry_lines)
    assert secret not in caplog.text and secret not in str(ei.value)


# --- S2: redact before shortening; URL-encoded variants -------------------------------------------

def test_s2_secret_at_truncation_boundary_leaves_no_fragment(monkeypatch):
    secret = "CG-test-demo-00000000000000"
    body = "x" * (http.MAX_BODY - 15) + " " + secret + " tail"
    monkeypatch.setattr(http, "session", lambda: StubSession(400, body, "text/html"))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get(NORMAL + "/ping", headers={"x-cg-demo-api-key": secret})
    text = str(ei.value)
    assert "CG-test" not in text and "00000000" not in text and "<redacted>" in text


def test_s2_secret_in_json_message_at_boundary(monkeypatch):
    secret = "CG-test-demo-00000000000000"
    body = '{"error_message": "' + "m" * (http.MAX_MESSAGE - 12) + " " + secret + '"}'
    monkeypatch.setattr(http, "session", lambda: StubSession(400, body))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get(NORMAL + "/ping", headers={"x-cg-demo-api-key": secret})
    assert "CG-test" not in str(ei.value) and "0000000" not in str(ei.value)


def test_s2_url_encoded_variants_are_redacted():
    from urllib.parse import quote, quote_plus
    secret = "ab+/=cd ef-12345"
    for variant in (secret, quote(secret, safe=""), quote(secret), quote_plus(secret)):
        out = http._redact(f"body {variant} end", [secret])
        assert out == "body <redacted> end", variant


# --- S3: secret values are redacted whatever the parameter is called -----------------------------

def test_s3_env_secret_under_neutral_param_name_is_redacted(monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", FINN)
    monkeypatch.setattr(http, "session", lambda: StubSession(401, '{"error": "bad"}'))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://finnhub.io/api/v1/x", params={"symbol": "AAPL", "sig": FINN})
    assert FINN not in str(ei.value) and "symbol=AAPL" in str(ei.value)


def test_s3_explicit_secrets_argument(monkeypatch):
    monkeypatch.setattr(http, "session", lambda: StubSession(401, '{"error": "bad"}'))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://x.test/a", params={"sig": "sigvalue-123456"}, secrets=["sigvalue-123456"])
    assert "sigvalue-123456" not in str(ei.value) and "<redacted>" in str(ei.value)


def test_s3_param_without_secret_value_is_kept(monkeypatch):
    monkeypatch.setattr(http, "session", lambda: StubSession(401, '{"error": "bad"}'))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://x.test/a", params={"sig": "plainvalue"})
    assert "sig=plainvalue" in str(ei.value)


# --- Review 1: throttle interval follows the access type at call time -----------------------------

@pytest.mark.parametrize("pro,demo,expected", [
    (None, None, 6.5), (None, DEMO, 2.2), (None, " \r", 6.5), (None, DEMO + "\r", 2.2), ("", "", 6.5),
])
def test_review1_interval_follows_environment_at_call_time(monkeypatch, pro, demo, expected):
    _env(monkeypatch, pro, demo)
    assert http._coingecko_interval() == expected


def test_review1_throttle_uses_callable_interval(monkeypatch):
    waits = []
    monkeypatch.setitem(http.HOST_INTERVALS, "api.coingecko.com", http._coingecko_interval)
    monkeypatch.setattr(http.time, "sleep", waits.append)
    _env(monkeypatch, demo=DEMO)
    http._host_last.clear()
    http._throttle("api.coingecko.com")
    http._throttle("api.coingecko.com")
    assert waits and 0 < waits[-1] <= 2.2 + 1e-6  # float rounding when time.monotonic() does not advance (Windows)
    _env(monkeypatch)  # key removed in the same process: the longer interval applies
    waits.clear()
    http._throttle("api.coingecko.com")
    assert waits and 2.2 < waits[-1] <= 6.5
