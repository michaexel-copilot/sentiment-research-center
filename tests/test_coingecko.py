"""CoinGecko access by key type (ADR-001) and error details in SourceUnavailable (ADR-002). Offline, placeholder keys only."""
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
    return [c for c in rec.calls if "coingecko.com" in c[0]]


def test_t2_call_sites_follow_environment_without_reload(monkeypatch):
    # same process, no importlib.reload: switch the environment between runs
    for other in CASES[:3]:
        _env(monkeypatch, other[1], other[2])
        cg = _run_calls(monkeypatch)
        assert len(cg) == 5
        for url, hdrs in cg:
            assert url.startswith(other[3] + "/")
            assert hdrs == other[4]


def test_t2_no_stale_binding():
    import src_center.ingest.context as ctx
    import src_center.ingest.crypto_meta as meta
    import src_center.ingest.prices as pr
    for mod in (ctx, meta, pr, builders):
        assert not hasattr(mod, "COINGECKO")
