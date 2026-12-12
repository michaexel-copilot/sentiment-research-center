"""Exercises the scoring + narrative plumbing against a fake OpenRouter client and a fake Claude Code CLI, without network."""

import json
import os
import re
import subprocess
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd

from src_center import config
from src_center.models import Asset
from src_center.narrative import writer
from src_center.nlp import llm, scorer
from src_center.storage import db
from src_center.timeutil import utcnow


def _response(params, cost=0.0004, finish="stop", fenced=False):
    user = params["messages"][1]["content"]
    ids = [int(i) for i in re.findall(r'<text id="(\d+)">', user)]
    if ids:
        payload = {"items": [{"id": i, "relevant": i % 2 == 1, "sentiment": 0.5, "confidence": 0.9,
                              "stance": "bullish", "horizon": "short", "catalyst_tags": ["earnings"],
                              "sarcasm_or_meme": False} for i in ids]}
    else:
        payload = {"headline": "BUY on improving sentiment", "thesis": "Price $123.45 rising.", "bull_points": ["a"],
                   "bear_points": ["b"], "dominant_narratives": ["c"], "upcoming_catalysts": [], "key_risks": ["d"]}
    text = json.dumps(payload)
    if fenced:
        text = f"```json\n{text}\n```"
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200, cost=cost,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=100))
    message = SimpleNamespace(content=text, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)


class FakeClient:
    def __init__(self, **kw):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.kw = kw

    def _create(self, **params):
        self.calls.append(params)
        return _response(params, **self.kw)


def _seed_texts(asset, n):
    now = utcnow()
    db.upsert_df("texts", pd.DataFrame([{
        "text_id": f"{asset.symbol}{i}", "asset_key": asset.key, "source": "google_news", "kind": "news",
        "title": f"{asset.name} headline number {i}", "body": "", "url": f"https://x/{asset.symbol}/{i}",
        "published_at": now - timedelta(hours=i), "engagement": 0.0, "author_label": None, "fetched_at": now,
    } for i in range(n)]))


def test_scoring(monkeypatch):
    os.environ["SRC_LLM_PROVIDER"] = "openrouter"
    fake = FakeClient()
    monkeypatch.setattr(llm, "_client", fake)
    assets = [Asset("NVDA", "NVIDIA Corporation", "stock"), Asset("BTC", "Bitcoin", "crypto")]
    for a in assets:
        _seed_texts(a, 25)  # 25 texts -> 2 requests per asset at 20 texts/request
    n = scorer.score(assets)
    scores = db.query_df("SELECT * FROM text_scores")
    usage = db.query_df("SELECT * FROM llm_usage")
    assert n == 50 and len(scores) == 50
    assert scores["relevant"].sum() == 26  # odd ids in chunks of 20 and 5 -> (10+3) per asset
    assert set(scores["model"]) == {config.settings()["llm"]["scoring_model"]}
    assert len(usage) == 4
    assert abs(usage["cost_usd"].sum() - 4 * 0.0004) < 1e-12      # OpenRouter-reported cost is logged as is
    assert usage["cache_read_tokens"].sum() == 400
    req = fake.calls[0]
    assert req["model"] == config.settings()["llm"]["scoring_model"]
    assert req["response_format"]["json_schema"]["strict"] is True
    assert req["extra_body"]["provider"] == {"require_parameters": True}
    assert req["extra_body"]["reasoning"] == {"enabled": False}  # scoring_reasoning: off


def test_fenced_json_and_truncation(monkeypatch):
    params = llm.openrouter_kwargs(
        llm.structured_params("m", "low", "sys", '<text id="1">x</text>', {"type": "object"}, "t"))
    assert llm._parse(_response(params, fenced=True), "x")["items"][0]["id"] == 1
    assert llm._parse(_response(params, finish="length"), "x") is None
    assert params["extra_body"]["reasoning"] == {"effort": "low", "exclude": True}


def test_cost_fallback_to_configured_prices():
    model = config.settings()["llm"]["scoring_model"]
    price = config.settings()["llm"]["prices"][model]
    usage = SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000)  # no .cost reported
    assert abs(llm._cost(model, usage) - (price["input"] + price["output"])) < 1e-9


def test_narrative_flags_unverified_numbers(monkeypatch):
    os.environ["SRC_LLM_PROVIDER"] = "openrouter"
    monkeypatch.setattr(llm, "_client", FakeClient())
    asset = Asset("NVDA", "NVIDIA Corporation", "stock")
    sig = {"signal": "BUY", "rule": "composite >= 65", "composite": 70.0, "confidence": 0.8,
           "subscores": {"trend": 70}, "reasons": {"trend": ["up"]}, "flags": [], "drivers": ["Trend 70"]}
    out = writer.write_many([(asset, {}, {"Price": {"Price": "$120.00"}}, sig, {"bullish": [], "bearish": []})])
    assert out[asset.key]["headline"].startswith("BUY")
    assert out[asset.key]["source"] == config.settings()["llm"]["narrative_model"]
    assert out[asset.key]["unverified_numbers"] == ["$123.45"]


def test_missing_key_fails_fast(monkeypatch):
    monkeypatch.setenv("SRC_LLM_PROVIDER", "openrouter")
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    try:
        llm.run({"a": {"model": "m"}}, "score")
    except llm.LLMSetupError as exc:
        assert "OPENROUTER_API_KEY" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


class FakeCLI:
    """Stands in for `claude -p --output-format json --json-schema ...` and for `claude --version`.

    `calls` holds only the scoring calls; `--version` calls go to `version_calls`.
    `versions`: successive `--version` outputs (the last one repeats; None = exit 1, exception = raised). `model`: id reported in `modelUsage`
    (None = no `modelUsage` field). `mode`: "ok" | "invalid_json" | "timeout"."""

    def __init__(self, error=None, versions=("2.1.332 (Claude Code)",), model="claude-opus-5-5", mode="ok"):
        self.calls = []
        self.version_calls = []
        self.error = error
        self.versions = list(versions)
        self.model = model
        self.mode = mode

    def __call__(self, cmd, input=None, env=None, **kw):
        if cmd[1:] == ["--version"]:
            self.version_calls.append({"cmd": cmd, "env": env})
            version = self.versions[min(len(self.version_calls) - 1, len(self.versions) - 1)]
            if isinstance(version, BaseException):  # e.g. TimeoutExpired, OSError, UnicodeDecodeError
                raise version
            if version is None:  # exit code != 0
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")
            return subprocess.CompletedProcess(cmd, 0, stdout=version + "\n", stderr="")
        self.calls.append({"cmd": cmd, "input": input, "env": env})
        if self.mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        if self.mode == "invalid_json":
            return subprocess.CompletedProcess(cmd, 1, stdout="not json", stderr="boom")
        if self.error:
            out = {"type": "result", "subtype": "success", "is_error": True, "result": self.error,
                   "api_error_status": 429, "usage": {"input_tokens": 7, "output_tokens": 0},
                   "modelUsage": {self.model: {"inputTokens": 7}} if self.model else {}}
        else:
            payload = json.loads(_response({"messages": [None, {"content": input}]}).choices[0].message.content)
            out = {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn",
                   "result": json.dumps(payload), "structured_output": payload, "total_cost_usd": 0.01,
                   "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 100,
                             "cache_creation_input_tokens": 50}}
            if self.model is not None:
                out["modelUsage"] = {self.model: {"inputTokens": 1000, "outputTokens": 200,
                                                  "canonicalModel": "canonical-differs"}}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")


def _use_claude(monkeypatch, cli):
    monkeypatch.setenv("SRC_LLM_PROVIDER", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-be-used")
    monkeypatch.setattr(llm, "check_claude", lambda: None)
    monkeypatch.setattr(llm, "claude_cli", lambda: "claude")
    monkeypatch.setattr(llm.subprocess, "run", cli)


def test_scoring_with_claude_subscription(monkeypatch):
    cli = FakeCLI()
    _use_claude(monkeypatch, cli)
    asset = Asset("NVDA", "NVIDIA Corporation", "stock")
    _seed_texts(asset, 25)
    assert scorer.score([asset]) == 25
    scores = db.query_df("SELECT * FROM text_scores")
    usage = db.query_df("SELECT * FROM llm_usage")
    claude_cfg = config.settings()["llm"]["claude"]
    assert set(scores["model"]) == {claude_cfg["scoring_model"]}
    assert len(usage) == 2 and usage["cost_usd"].sum() == 0  # covered by the subscription
    assert usage["cache_read_tokens"].sum() == 200 and usage["cache_write_tokens"].sum() == 100
    call = cli.calls[0]
    cmd = call["cmd"]
    assert cmd[cmd.index("--model") + 1] == claude_cfg["scoring_model"]
    assert json.loads(cmd[cmd.index("--json-schema") + 1])["type"] == "object"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert '<text id="1">' in call["input"]
    assert "ANTHROPIC_API_KEY" not in call["env"]  # never bill an API key instead of the subscription


def test_claude_effort_mapping():
    params = llm.structured_params("claude-opus-5-5", "off", "sys", "user", {"type": "object"}, "t")
    cmd = llm.claude_command(params)
    assert cmd[cmd.index("--effort") + 1] == "low"


def test_claude_errors_are_dropped(monkeypatch):
    _use_claude(monkeypatch, FakeCLI(error="usage limit reached"))
    params = llm.structured_params("claude-opus-5-5", "low", "sys", "user", {"type": "object"}, "t")
    assert llm.run({"a": params}, "score") == {}


def test_claude_missing_cli_fails_fast(monkeypatch):
    monkeypatch.setenv("SRC_LLM_PROVIDER", "claude")
    monkeypatch.setattr(llm, "claude_cli", lambda: None)
    llm.check_claude.cache_clear()
    try:
        llm.run({"a": {"model": "m"}}, "score")
    except llm.LLMSetupError as exc:
        assert "Claude Code CLI not found" in str(exc)
    else:
        raise AssertionError("expected LLMSetupError")


# --- Package B: model id and CLI version per call ---------------------------------------------------------------

def _req(i=1, model="claude-opus-5-5"):
    return {f"c{i}": llm.structured_params(model, "low", "sys", f'<text id="{i}">x</text>', {"type": "object"}, "t")}


def _reqs(n, model="claude-opus-5-5"):
    out = {}
    for i in range(1, n + 1):
        out.update(_req(i, model))
    return out


def test_b_t1_each_call_row_has_model_version_provider(monkeypatch):
    cli = FakeCLI()
    _use_claude(monkeypatch, cli)
    asset = Asset("NVDA", "NVIDIA Corporation", "stock")
    _seed_texts(asset, 25)
    assert scorer.score([asset]) == 25
    usage = db.query_df("SELECT * FROM llm_usage")
    assert len(usage) == 2
    assert usage["ts"].notna().all()
    assert set(usage["reported_model"]) == {"claude-opus-5-5"}
    assert set(usage["cli_version"]) == {"2.1.332 (Claude Code)"}
    assert set(usage["provider"]) == {"claude"}
    assert set(usage["stage"]) == {"score"}
    assert len(cli.version_calls) == 2  # start and end of the stage


def test_b_t2_deviating_and_missing_model_warn_once(monkeypatch, caplog):
    for model, expect in (("claude-sonnet-5-5", "claude-sonnet-5-5; requested: claude-opus-5-5"), (None, "3 reported no model id")):
        db.execute("DELETE FROM llm_usage")
        caplog.clear()
        _use_claude(monkeypatch, FakeCLI(model=model))
        with caplog.at_level("WARNING", logger=llm.log.name):
            out = llm.run(_reqs(3), "score")
        assert len(out) == 3  # the run goes on
        warnings = [r.getMessage() for r in caplog.records if "reported a different model" in r.getMessage()]
        assert len(warnings) == 1 and expect in warnings[0], warnings
        usage = db.query_df("SELECT reported_model FROM llm_usage")
        assert len(usage) == 3
        if model is None:
            assert usage["reported_model"].isna().all()


def test_b_t2_exact_match_deviation_warns_equal_does_not(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(model="claude-opus-5-5-20260101"))  # suffix is a deviation: exact comparison
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2), "score")
    assert any("claude-opus-5-5-20260101" in r.getMessage() for r in caplog.records)
    caplog.clear()
    _use_claude(monkeypatch, FakeCLI())
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2), "score")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_b_t3_version_change_warns_and_is_logged(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(versions=("2.1.332 (Claude Code)", "2.1.400 (Claude Code)")))
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2), "score")
    assert any("version changed" in r.getMessage() for r in caplog.records)
    versions = db.query_df("SELECT phase, version, stage FROM llm_cli_versions ORDER BY ts, phase DESC")
    assert dict(zip(versions["phase"], versions["version"])) == {"start": "2.1.332 (Claude Code)",
                                                                 "end": "2.1.400 (Claude Code)"}
    assert set(db.query_df("SELECT cli_version FROM llm_usage")["cli_version"]) == {"2.1.332 (Claude Code)"}
    db.close()
    caplog.clear()
    _use_claude(monkeypatch, FakeCLI())
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2), "score")
    assert not any("version changed" in r.getMessage() for r in caplog.records)


def test_b_t4_migration_of_old_database(monkeypatch):
    import duckdb
    path = config.path("db")
    path.parent.mkdir(parents=True, exist_ok=True)
    old = duckdb.connect(str(path))
    old.execute("""CREATE TABLE llm_usage (ts TIMESTAMP, run_id VARCHAR, stage VARCHAR, model VARCHAR, batch BOOLEAN,
        input_tokens BIGINT, output_tokens BIGINT, cache_read_tokens BIGINT, cache_write_tokens BIGINT,
        cost_usd DOUBLE)""")
    old.execute("INSERT INTO llm_usage VALUES (now(), 'old', 'score', 'm', false, 1, 2, 3, 4, 0.5)")
    old.close()
    db.close()
    for _ in range(2):  # second migration has no effect
        db.close()
        cols = set(db.query_df("SELECT column_name FROM information_schema.columns "
                               "WHERE table_name = 'llm_usage'")["column_name"])
        assert {"reported_model", "cli_version", "provider"} <= cols
    row = db.query_df("SELECT * FROM llm_usage").iloc[0]
    assert row["run_id"] == "old" and pd.isna(row["reported_model"]) and pd.isna(row["cli_version"]) \
        and pd.isna(row["provider"])
    assert "llm_cli_versions" in db.APPEND_ONLY
    snap = db.publish_snapshot()
    ro = duckdb.connect(str(snap), read_only=True)
    try:
        tables = {r[0] for r in ro.execute("SHOW TABLES").fetchall()}
        assert "llm_cli_versions" in tables
        assert {"reported_model", "cli_version", "provider"} <= {
            r[0] for r in ro.execute("SELECT column_name FROM information_schema.columns "
                                     "WHERE table_name = 'llm_usage'").fetchall()}
    finally:
        ro.close()


def test_b_t5_openrouter_records_provider_and_response_model(monkeypatch, caplog):
    os.environ["SRC_LLM_PROVIDER"] = "openrouter"
    fake = FakeClient()
    orig = fake._create

    def create(**params):
        r = orig(**params)
        r.model = "deepseek/deepseek-v4.1-flash-20260101"
        return r

    fake.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    monkeypatch.setattr(llm, "_client", fake)
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run({"a": llm.structured_params("deepseek/deepseek-v4.1-flash", "off", "s",
                                            '<text id="1">x</text>', {"type": "object"}, "t")}, "score")
    row = db.query_df("SELECT * FROM llm_usage").iloc[0]
    assert row["provider"] == "openrouter" and row["reported_model"] == "deepseek/deepseek-v4.1-flash-20260101"
    assert pd.isna(row["cli_version"])
    assert any("not claude" in r.getMessage() for r in caplog.records)
    assert db.query_df("SELECT * FROM llm_cli_versions").empty


def test_b_t6_failed_calls_get_a_row_without_model(monkeypatch):
    # L6: timeout / invalid JSON -> tokens 0, reported_model NULL
    for kw in ({"mode": "invalid_json"}, {"mode": "timeout"}):
        db.execute("DELETE FROM llm_usage")
        _use_claude(monkeypatch, FakeCLI(**kw))
        assert llm.run(_reqs(2), "score") == {}
        usage = db.query_df("SELECT * FROM llm_usage")
        assert len(usage) == 2, kw
        assert usage["reported_model"].isna().all() and (usage["input_tokens"] == 0).all()
        assert set(usage["provider"]) == {"claude"} and set(usage["cli_version"]) == {"2.1.332 (Claude Code)"}


def test_b_t6_is_error_with_readable_json_keeps_model_and_tokens(monkeypatch):
    db.execute("DELETE FROM llm_usage")
    _use_claude(monkeypatch, FakeCLI(error="usage limit reached"))
    assert llm.run(_reqs(2), "score") == {}
    usage = db.query_df("SELECT * FROM llm_usage")
    assert len(usage) == 2
    assert set(usage["reported_model"]) == {"claude-opus-5-5"} and (usage["input_tokens"] == 7).all()


def test_b_t1_reported_model_from_key_not_canonical_and_ts_is_call_end(monkeypatch):
    from datetime import datetime, timezone
    _use_claude(monkeypatch, FakeCLI())  # canonicalModel in the fake is "canonical-differs"
    before = datetime.now(timezone.utc).replace(tzinfo=None)
    llm.run(_reqs(2), "score")
    after = datetime.now(timezone.utc).replace(tzinfo=None)
    usage = db.query_df("SELECT * FROM llm_usage")
    assert set(usage["reported_model"]) == {"claude-opus-5-5"}
    assert all(before <= t.to_pydatetime() <= after for t in usage["ts"])


def test_b_t2c_requested_equals_reported_but_not_default_no_warning(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(model="other-model"))
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2, model="other-model"), "score")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_b_t8_narrative_stage_is_separate(monkeypatch):
    _use_claude(monkeypatch, FakeCLI())
    asset = Asset("NVDA", "NVIDIA Corporation", "stock")
    _seed_texts(asset, 3)
    scorer.score([asset])
    sig = {"signal": "BUY", "rule": "composite >= 65", "composite": 70.0, "confidence": 0.8,
           "subscores": {"trend": 70}, "reasons": {"trend": ["up"]}, "flags": [], "drivers": ["Trend 70"]}
    writer.write_many([(asset, {}, {"Price": {"Price": "$120.00"}}, sig, {"bullish": [], "bearish": []})])
    stages = db.query_df("SELECT stage, count(*) n FROM llm_usage GROUP BY stage")
    assert "narrative" in set(stages["stage"]) and len(stages) == 2
    assert set(db.query_df("SELECT stage FROM llm_cli_versions")["stage"]) == set(stages["stage"])


def test_b_t9_empty_stage_writes_nothing_and_does_not_warn(monkeypatch, caplog):
    cli = FakeCLI()
    _use_claude(monkeypatch, cli)
    with caplog.at_level("WARNING", logger=llm.log.name):
        assert llm.run({}, "score") == {}
    # Documented behaviour (L5): a stage without requests returns early, no --version call, no rows, no warning.
    assert cli.version_calls == [] and not caplog.records
    assert db.query_df("SELECT * FROM llm_usage").empty and db.query_df("SELECT * FROM llm_cli_versions").empty


def test_extract_reported_model():
    assert llm.extract_reported_model({"modelUsage": {"claude-opus-5-5": {}}}) == "claude-opus-5-5"
    assert llm.extract_reported_model({"modelUsage": {"b": {}, "a": {}}}) == "a,b"
    assert llm.extract_reported_model({"modelUsage": {}}) is None
    assert llm.extract_reported_model({}) is None
    assert llm.extract_reported_model(None) is None


# --- Nacharbeit Paket B (Review/Sicherheit) -------------------------------------------------------------------------

def _versions_table():
    return db.query_df("SELECT stage, phase, version FROM llm_cli_versions ORDER BY ts")


def _wrap_cli(cli, mutate):
    """FakeCLI whose request output (not --version) is changed by `mutate(data)`."""
    def wrapped(cmd, input=None, env=None, **kw):
        proc = cli(cmd, input=input, env=env, **kw)
        if cmd[1:] != ["--version"]:
            data = json.loads(proc.stdout)
            mutate(data)
            proc = subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data), stderr="")
        return proc
    return wrapped


def test_b_t3_none_at_end_warns(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(versions=("2.1.332 (Claude Code)", None)))
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2), "score")
    assert any("version changed" in r.getMessage() for r in caplog.records)
    t = _versions_table()
    assert list(t["phase"]) == ["start", "end"]
    assert not t["version"].isna().iloc[0] and t["version"].isna().iloc[1]


def test_b_t3_none_at_start_row_with_null(monkeypatch):
    _use_claude(monkeypatch, FakeCLI(versions=(None, "2.1.332 (Claude Code)")))
    llm.run(_reqs(2), "score")
    t = _versions_table()
    assert list(t["phase"]) == ["start", "end"]
    assert t["version"].isna().iloc[0] and not t["version"].isna().iloc[1]
    assert db.query_df("SELECT cli_version FROM llm_usage")["cli_version"].isna().all()


def test_b_t3_two_stages_four_measurements(monkeypatch):
    _use_claude(monkeypatch, FakeCLI())
    llm.run(_reqs(1), "score")
    llm.run(_reqs(1), "narrative")
    t = db.query_df("SELECT stage, phase FROM llm_cli_versions")
    assert len(t) == 4
    assert sorted(zip(t["stage"], t["phase"])) == [("narrative", "end"), ("narrative", "start"),
                                                   ("score", "end"), ("score", "start")]


def test_claude_version_error_paths(monkeypatch):
    for bad in (None, subprocess.TimeoutExpired("claude", 1), OSError("x"),
                UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")):
        monkeypatch.setattr(llm, "claude_cli", lambda: "claude")
        monkeypatch.setattr(llm.subprocess, "run", FakeCLI(versions=(bad,)))
        assert llm.claude_version() is None, bad
    monkeypatch.setattr(llm, "claude_cli", lambda: None)
    assert llm.claude_version() is None


def test_claude_version_first_line_and_pattern(monkeypatch):
    monkeypatch.setattr(llm, "claude_cli", lambda: "claude")
    monkeypatch.setattr(llm.subprocess, "run", FakeCLI(versions=("2.1.332 (Claude Code)\nsecond line",)))
    assert llm.claude_version() == "2.1.332 (Claude Code)"
    for bad in ("hello world", "2.1.332 " + "x" * 200, "Error: something\n2.1.1", "2.1.3 (a\x1bb)"):
        monkeypatch.setattr(llm.subprocess, "run", FakeCLI(versions=(bad,)))
        assert llm.claude_version() is None, bad


def test_end_measurement_and_warning_written_on_pool_exception(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI())

    def boom(cid, params, stage, version, calls):
        calls.append((params["model"], "other"))
        raise RuntimeError("pool failure")

    monkeypatch.setattr(llm, "_one_claude", boom)
    with caplog.at_level("WARNING", logger=llm.log.name):
        try:
            llm.run(_reqs(2), "score")
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError")
    assert list(_versions_table()["phase"]) == ["start", "end"]
    assert any("reported a different model" in r.getMessage() for r in caplog.records)


def test_b_t2b_model_usage_not_an_object_counts_as_missing(monkeypatch, caplog):
    assert llm.extract_reported_model({"modelUsage": "claude-opus-5-5"}) is None
    assert llm.extract_reported_model({"modelUsage": ["a"]}) is None
    _use_claude(monkeypatch, _wrap_cli(FakeCLI(), lambda d: d.update(modelUsage="claude-opus-5-5")))
    with caplog.at_level("WARNING", logger=llm.log.name):
        assert len(llm.run(_reqs(2), "score")) == 2
    assert db.query_df("SELECT reported_model FROM llm_usage")["reported_model"].isna().all()
    assert any("2 reported no model id" in r.getMessage() for r in caplog.records)


def test_invalid_usage_field_is_treated_like_invalid_json(monkeypatch):
    for bad in ("text", {"input_tokens": "5"}, {"output_tokens": 1.5}, ["x"]):
        db.execute("DELETE FROM llm_usage")
        _use_claude(monkeypatch, _wrap_cli(FakeCLI(), lambda d, b=bad: d.update(usage=b)))
        assert llm.run(_reqs(2), "score") == {}  # no exception, calls dropped
        usage = db.query_df("SELECT * FROM llm_usage")
        assert len(usage) == 2 and usage["reported_model"].isna().all() and (usage["input_tokens"] == 0).all()


def test_decode_errors_replaced_in_both_cli_calls(monkeypatch):
    seen = []
    cli = FakeCLI()

    def spy(cmd, **kw):
        seen.append(kw.get("errors"))
        return cli(cmd, **kw)

    _use_claude(monkeypatch, spy)
    llm.run(_reqs(1), "score")
    assert len(seen) == 3 and set(seen) == {"replace"}  # --version twice and the request itself


def test_log_output_sanitises_control_characters(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(model="evil\nFAKE LOG LINE\x1b[31m"))
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(1), "score")
    msgs = [r.getMessage() for r in caplog.records]
    assert msgs and all("\n" not in m and "\x1b" not in m for m in msgs)
    assert db.query_df("SELECT reported_model FROM llm_usage")["reported_model"].iloc[0].startswith("evil\n")
