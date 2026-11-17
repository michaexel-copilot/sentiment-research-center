"""Unabhaengige QA-Tests zu src-coingecko-400 (Testplan der Akte). Offline, nur Platzhalter-Schluessel."""
import logging

import pytest

from src_center import http, pipeline
from src_center.storage import db
from src_center.universe import builders

DEMO = "CG-qa-demo-0000000000000000"
PRO = "CG-qa-pro-00000000000000000"
FINNHUB = "qa-finnhub-token-0000000000"
CG = "https://api.coingecko.com/api/v3"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    http._failures.clear()
    http._host_last.clear()
    for host in list(http.HOST_INTERVALS):
        monkeypatch.setitem(http.HOST_INTERVALS, host, 0)
    monkeypatch.setenv("SRC_LLM_PROVIDER", "none")
    for name in ("COINGECKO_PRO_API_KEY", "COINGECKO_DEMO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    yield
    http._failures.clear()


def _resp(status, body, url, ctype="application/json"):
    import requests
    r = requests.Response()
    r.status_code = status
    r._content = body.encode() if isinstance(body, str) else body
    r.url = url
    r.reason = {400: "Bad Request", 429: "Too Many Requests", 401: "Unauthorized"}.get(status, "Error")
    if ctype:
        r.headers["content-type"] = ctype
    return r


class Stub:
    def __init__(self, status, body, ctype="application/json"):
        self.status, self.body, self.ctype = status, body, ctype

    def get(self, url, params=None, headers=None, timeout=None):
        from urllib.parse import urlencode
        full = url + ("?" + urlencode(params) if params else "")
        return _resp(self.status, self.body, full, self.ctype)


def _fail(monkeypatch, status, body, ctype="application/json", url=CG + "/global", **kw):
    monkeypatch.setattr(http, "session", lambda: Stub(status, body, ctype))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get(url, **kw)
    return str(ei.value)


# --- AK 1/5: Logzeile ueber pipeline.run ---------------------------------------------------------
@pytest.mark.parametrize("pro,demo,expected", [(None, DEMO, "demo"), (PRO, None, "pro"), (None, None, "keyless"),
                                               (PRO, DEMO, "pro")])
def test_pipeline_run_logs_access(monkeypatch, caplog, pro, demo, expected):
    for n, v in (("COINGECKO_PRO_API_KEY", pro), ("COINGECKO_DEMO_API_KEY", demo)):
        if v:
            monkeypatch.setenv(n, v)
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    with caplog.at_level(logging.INFO):
        pipeline.run([], "qa", skip_ingest=True, pdf=False)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("CoinGecko access:")]
    assert lines == [f"CoinGecko access: {expected}"]
    assert PRO not in caplog.text and DEMO not in caplog.text


# --- Randfaelle Fehlerkoerper ---------------------------------------------------------------------
def test_400_without_json_body(monkeypatch):
    text = _fail(monkeypatch, 400, "", ctype=None)
    assert "400 Client Error" in text and "error_code" not in text


def test_400_with_html_body_is_short_and_single_line(monkeypatch):
    text = _fail(monkeypatch, 400, "<html>\r\n<body>" + "y" * 1000 + "</body></html>", ctype="text/html")
    assert "\n" not in text and "\r" not in text and len(text) < 600


def test_429_keeps_status_and_code(monkeypatch):
    body = '{"status": {"error_code": 429, "error_message": "You\'ve exceeded the Rate Limit."}}'
    text = _fail(monkeypatch, 429, body)
    assert "429" in text and "error_code=429" in text and "Rate Limit" in text


def test_429_without_json(monkeypatch):
    text = _fail(monkeypatch, 429, "Too many requests", ctype="text/plain")
    assert "429" in text and 'body="Too many requests"' in text


def test_very_long_message_is_truncated_and_one_line(monkeypatch):
    body = '{"error_code": 10010, "error_message": "' + ("A" * 5000) + '\nB\r\nC"}'
    text = _fail(monkeypatch, 400, body)
    assert len(text) < 700 and "\n" not in text and "\r" not in text and "…" in text


# --- Schluessel nie im Text ----------------------------------------------------------------------
def test_demo_key_with_cr_and_space_not_in_error(monkeypatch):
    monkeypatch.setenv("COINGECKO_DEMO_API_KEY", " " + DEMO + "\r\n")
    url, headers = builders.coingecko_request("/global")
    assert headers == {"x-cg-demo-api-key": DEMO}
    text = _fail(monkeypatch, 400, '{"error_code": 1, "error": "bad ' + DEMO + '"}', url=url, headers=headers)
    assert DEMO not in text


def test_finnhub_key_in_url_query_is_redacted_everywhere(monkeypatch, caplog):
    # Schluessel nur in der URL-Query (nicht in params): Mustererkennung muss greifen
    url = f"https://finnhub.io/api/v1/company-news?symbol=AAPL&token={FINNHUB}"
    with caplog.at_level(logging.DEBUG):
        text = _fail(monkeypatch, 401, '{"error": "Invalid API key"}', url=url)
    assert FINNHUB not in text and FINNHUB not in caplog.text
    assert "symbol=AAPL" in text


def test_finnhub_key_in_params_dict_not_in_cause_or_text(monkeypatch):
    monkeypatch.setattr(http, "session", lambda: Stub(401, '{"error": "x"}'))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://finnhub.io/api/v1/quote", params={"symbol": "AAPL", "token": FINNHUB})
    import traceback
    tb = "".join(traceback.format_exception(ei.value))
    assert FINNHUB not in str(ei.value) and FINNHUB not in tb


def test_non_json_200_branch_redacts_secret(monkeypatch):
    monkeypatch.setattr(http, "session", lambda: Stub(200, "<html>captcha</html>", "text/html"))
    with pytest.raises(http.SourceUnavailable) as ei:
        http.get("https://x.test/a?apikey=" + FINNHUB)
    assert FINNHUB not in str(ei.value) and "non-JSON" in str(ei.value)


def test_secret_in_error_body_with_header_key(monkeypatch):
    text = _fail(monkeypatch, 400, '{"error": "key ' + PRO + ' rejected"}', headers={"x-cg-pro-api-key": PRO})
    assert PRO not in text and "<redacted>" in text
