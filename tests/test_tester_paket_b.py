"""Unabhaengige Randfall-Tests des Testers zu Paket B (Modell-ID und CLI-Version je Aufruf). Nur Tests, kein Produktcode."""

import json
import subprocess
import threading

from src_center.nlp import llm
from src_center.storage import db

from test_llm_path import FakeCLI, _reqs, _use_claude, _wrap_cli


def _usage():
    return db.query_df("SELECT * FROM llm_usage")


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_tp_large_model_usage_is_joined_sorted_and_stored(monkeypatch, caplog):
    keys = {f"model-{i:04d}": {} for i in range(1000, 0, -1)}
    cli = _wrap_cli(FakeCLI(), lambda d: d.update(modelUsage=keys))
    _use_claude(monkeypatch, cli)
    with caplog.at_level("WARNING", logger=llm.log.name):
        out = llm.run(_reqs(2), "score")
    assert len(out) == 2
    rep = _usage()["reported_model"].iloc[0]
    assert rep == ",".join(sorted(keys)) and rep.count(",") == 999
    assert len([w for w in _warnings(caplog) if "reported a different model" in w]) == 1


def test_tp_empty_and_non_object_model_usage_count_as_missing(monkeypatch, caplog):
    for value in ({}, [], "x", None, 5, ["a"]):
        db.execute("DELETE FROM llm_usage")
        caplog.clear()
        _use_claude(monkeypatch, _wrap_cli(FakeCLI(), lambda d, v=value: d.update(modelUsage=v)))
        with caplog.at_level("WARNING", logger=llm.log.name):
            assert len(llm.run(_reqs(2), "score")) == 2
        assert _usage()["reported_model"].isna().all(), value
        assert any("2 reported no model id" in w for w in _warnings(caplog)), value


def test_tp_empty_string_model_key_does_not_crash(monkeypatch, caplog):
    _use_claude(monkeypatch, _wrap_cli(FakeCLI(), lambda d: d.update(modelUsage={"": {}})))
    with caplog.at_level("WARNING", logger=llm.log.name):
        assert len(llm.run(_reqs(1), "score")) == 1
    assert len(_usage()) == 1


def test_tp_unicode_and_hostile_model_id_is_stored_and_log_is_sanitised(monkeypatch, caplog):
    model = "claude-öpus-5-5‮\nFAKE LOG LINE\x1b[31m"
    _use_claude(monkeypatch, _wrap_cli(FakeCLI(), lambda d: d.update(modelUsage={model: {}})))
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(1), "score")
    assert _usage()["reported_model"].iloc[0] == model
    for w in _warnings(caplog):
        assert "\n" not in w and "\x1b" not in w


def test_tp_unicode_version_with_umlaut_is_accepted_other_symbols_rejected(monkeypatch):
    _use_claude(monkeypatch, FakeCLI(versions=("2.1.332 (Claude Cöde)",)))
    assert llm.claude_version() == "2.1.332 (Claude Cöde)"
    for bad in ("2.1.332 ✓", "v2.1.332", "2.1.332 (Claude Code) extra", "‮2.1.332", "2", "x" * 500):
        _use_claude(monkeypatch, FakeCLI(versions=(bad,)))
        assert llm.claude_version() is None, bad


def test_tp_multiline_version_uses_first_line_and_empty_is_none(monkeypatch):
    _use_claude(monkeypatch, FakeCLI(versions=("2.1.332 (Claude Code)\nsecond line",)))
    assert llm.claude_version() == "2.1.332 (Claude Code)"
    _use_claude(monkeypatch, FakeCLI(versions=("",)))
    assert llm.claude_version() is None


def test_tp_version_end_raises_oserror_is_recorded_as_null_and_warns(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(versions=("2.1.332 (Claude Code)", OSError("gone"))))
    with caplog.at_level("WARNING", logger=llm.log.name):
        assert len(llm.run(_reqs(2), "score")) == 2
    rows = db.query_df("SELECT phase, version FROM llm_cli_versions")
    assert dict(zip(rows["phase"], rows["version"]))["start"] == "2.1.332 (Claude Code)"
    assert rows[rows["phase"] == "end"]["version"].isna().all()
    assert any("version changed" in w for w in _warnings(caplog))


def test_tp_both_versions_none_no_change_warning(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(versions=(None,)))
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(2), "score")
    assert not any("version changed" in w for w in _warnings(caplog))
    assert len(db.query_df("SELECT * FROM llm_cli_versions")) == 2
    assert _usage()["cli_version"].isna().all()


def test_tp_usage_with_float_bool_string_and_list_values(monkeypatch):
    for usage in ({"input_tokens": 1.5}, {"input_tokens": True}, {"input_tokens": "7"}, ["x"], "x"):
        db.execute("DELETE FROM llm_usage")
        _use_claude(monkeypatch, _wrap_cli(FakeCLI(), lambda d, u=usage: d.update(usage=u)))
        out = llm.run(_reqs(1), "score")
        rows = _usage()
        assert len(rows) == 1 and not out, usage  # treated like a failed call, still exactly one row
        assert rows["reported_model"].isna().all() and (rows["input_tokens"] == 0).all(), usage


def test_tp_top_level_json_not_an_object_gives_one_row(monkeypatch):
    def run(cmd, input=None, env=None, **kw):
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="2.1.332 (Claude Code)\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="[1, 2]", stderr="")
    _use_claude(monkeypatch, run)
    assert llm.run(_reqs(2), "score") == {}
    assert len(_usage()) == 2


def test_tp_mixed_models_in_one_stage_warn_once_with_counts(monkeypatch, caplog):
    state = {"n": 0}
    lock = threading.Lock()
    base = FakeCLI()

    def run(cmd, input=None, env=None, **kw):
        proc = base(cmd, input=input, env=env, **kw)
        if cmd[1:] == ["--version"]:
            return proc
        with lock:
            state["n"] += 1
            n = state["n"]
        data = json.loads(proc.stdout)
        data["modelUsage"] = {"claude-opus-5-5": {}} if n % 2 else {"other": {}}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data), stderr="")
    _use_claude(monkeypatch, run)
    with caplog.at_level("WARNING", logger=llm.log.name):
        llm.run(_reqs(10), "score")
    ws = [w for w in _warnings(caplog) if "reported a different model" in w]
    assert len(ws) == 1 and "of 10 calls, 5 reported a different model" in ws[0]


def test_tp_many_parallel_calls_exactly_one_row_each(monkeypatch):
    _use_claude(monkeypatch, FakeCLI())
    assert len(llm.run(_reqs(60), "score")) == 60
    assert len(_usage()) == 60
    assert len(db.query_df("SELECT * FROM llm_cli_versions")) == 2


def test_tp_concurrent_stages_do_not_mix_up_measurements(monkeypatch):
    _use_claude(monkeypatch, FakeCLI())
    errors = []

    def work(stage):
        try:
            llm.run(_reqs(10), stage)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=work, args=(s,)) for s in ("score", "narrative")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    rows = db.query_df("SELECT stage, phase, count(*) n FROM llm_cli_versions GROUP BY stage, phase")
    assert len(rows) == 4 and (rows["n"] == 1).all()
    assert db.query_df("SELECT stage, count(*) n FROM llm_usage GROUP BY stage")["n"].tolist() == [10, 10]


def test_tp_all_calls_time_out_rows_written_and_one_warning(monkeypatch, caplog):
    _use_claude(monkeypatch, FakeCLI(mode="timeout"))
    with caplog.at_level("WARNING", logger=llm.log.name):
        assert llm.run(_reqs(3), "score") == {}
    rows = _usage()
    assert len(rows) == 3 and (rows["input_tokens"] == 0).all() and rows["reported_model"].isna().all()
    assert len([w for w in _warnings(caplog) if "3 reported no model id" in w]) == 1


def test_tp_snapshot_contains_rows_of_both_tables(monkeypatch):
    import duckdb
    _use_claude(monkeypatch, FakeCLI())
    llm.run(_reqs(2), "score")
    snap = db.publish_snapshot()
    ro = duckdb.connect(str(snap), read_only=True)
    try:
        assert ro.execute("SELECT count(*) FROM llm_usage").fetchone()[0] == 2
        assert ro.execute("SELECT count(*) FROM llm_cli_versions").fetchone()[0] == 2
    finally:
        ro.close()


def test_tp_no_hardcoded_model_constant_in_src():
    out = subprocess.run(["git", "grep", "-n", "claude-opus-5-5", "--", "src"], capture_output=True, text=True)
    assert out.stdout.strip() == "", out.stdout
