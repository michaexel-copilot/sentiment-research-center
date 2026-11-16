"""Run completion: snapshot failure, LLM setup abort, opt-in VADER fallback, CLI exit code. No network, no LLM."""

import json
import time
from datetime import timedelta

import pandas as pd
import pytest
from typer.testing import CliRunner

from src_center import cli, pipeline
from src_center.models import Asset
from src_center.nlp import llm, scorer
from src_center.storage import db
from src_center.timeutil import utcnow


def _seed_texts(asset, n):
    now = utcnow()
    db.upsert_df("texts", pd.DataFrame([{
        "text_id": f"{asset.symbol}{i}", "asset_key": asset.key, "source": "google_news", "kind": "news",
        "title": f"{asset.name} headline number {i}", "body": "", "url": f"https://x/{asset.symbol}/{i}",
        "published_at": now - timedelta(hours=i), "engagement": 0.0, "author_label": None, "fetched_at": now,
    } for i in range(n)]))


def _status(run_id):
    row = db.query_df("SELECT status, errors, finished_at FROM runs WHERE run_id = ?", [run_id]).iloc[0]
    return row["status"], json.loads(row["errors"]), row["finished_at"]


def _run():
    return pipeline.run([], "test", skip_ingest=True, pdf=False)


def test_snapshot_failure_makes_run_partial(monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(db, "publish_snapshot", boom)
    report = _run()
    assert "disk full" in report.errors["snapshot"]
    status, errors, finished = _status(report.run_id)
    assert status == "partial" and "snapshot" in errors and finished is not None


def test_clean_run_is_ok(monkeypatch):
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    status, errors, _ = _status(_run().run_id)
    assert status == "ok" and errors == {}


def test_setup_error_publishes_snapshot_and_marks_failed(monkeypatch):
    published = []
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: published.append(1))

    def no_login(assets, vader=False):
        raise llm.LLMSetupError("Claude Code is not logged in")
    monkeypatch.setattr(scorer, "score", no_login)
    monkeypatch.delenv("SRC_LLM_FALLBACK", raising=False)
    with pytest.raises(llm.LLMSetupError):
        _run()
    assert published == [1]
    run_id = db.query_df("SELECT run_id FROM runs").iloc[0]["run_id"]
    status, errors, finished = _status(run_id)
    assert status == "failed" and "scoring" in errors and finished is not None


def test_vader_fallback_continues_and_is_partial(monkeypatch):
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    monkeypatch.setenv("SRC_LLM_FALLBACK", "vader")
    calls = []

    def score(assets, vader=False):
        calls.append(vader)
        if not vader:
            raise llm.LLMSetupError("not logged in")
        return 7
    monkeypatch.setattr(scorer, "score", score)
    report = _run()
    assert calls == [False, True] and report.scored_texts == 7
    assert "scoring" not in report.errors and "scoring_fallback" in report.errors
    assert _status(report.run_id)[0] == "partial"


def test_scorer_vader_flag_overrides_provider(monkeypatch):
    monkeypatch.setenv("SRC_LLM_PROVIDER", "claude")  # would need the CLI; vader=True must not touch it
    asset = Asset("NVDA", "NVIDIA Corporation", "stock")
    _seed_texts(asset, 3)
    assert scorer.score([asset], vader=True) == 3
    assert set(db.query_df("SELECT model FROM text_scores")["model"]) == {"vader"}


@pytest.mark.parametrize("key,code", [("snapshot", 1), ("scoring", 1), ("stock:X", 0), ("scoring_fallback", 1)])
def test_cli_exit_code(monkeypatch, key, code):
    report = pipeline.RunReport(run_id="r", scope="s", errors={key: "boom"})
    monkeypatch.setattr(cli, "_setup", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: report)
    from src_center.universe import builders
    monkeypatch.setattr(builders, "resolve", lambda s, c=None: Asset("NVDA", "NVIDIA", "stock"))
    result = CliRunner().invoke(cli.app, ["run", "-a", "NVDA"])
    assert result.exit_code == code


def _score_setup_error(assets, vader=False):
    raise llm.LLMSetupError("Claude Code is not logged in")


def _only_run():
    return db.query_df("SELECT run_id FROM runs").iloc[0]["run_id"]


def test_real_snapshot_is_newer_than_run_start():
    t0 = time.time()
    _run()
    snap = db.snapshot_path()
    assert snap.exists() and snap.stat().st_mtime >= t0


def test_setup_error_and_snapshot_error_both_recorded(monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(db, "publish_snapshot", boom)
    monkeypatch.setattr(scorer, "score", _score_setup_error)
    monkeypatch.delenv("SRC_LLM_FALLBACK", raising=False)
    with pytest.raises(llm.LLMSetupError):
        _run()
    status, errors, _ = _status(_only_run())
    assert status == "failed" and "scoring" in errors and "snapshot" in errors


def test_vader_fallback_also_fails(monkeypatch):
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    monkeypatch.setenv("SRC_LLM_FALLBACK", "vader")

    def score(assets, vader=False):
        raise RuntimeError("vader broken") if vader else llm.LLMSetupError("no login")
    monkeypatch.setattr(scorer, "score", score)
    report = _run()
    assert "scoring" in report.errors and "scoring_fallback" in report.errors
    assert _status(report.run_id)[0] == "partial"


def test_fallback_value_is_case_and_space_insensitive(monkeypatch):
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    monkeypatch.setenv("SRC_LLM_FALLBACK", " VADER ")
    monkeypatch.setattr(scorer, "score", lambda a, vader=False: 1 if vader else _score_setup_error(a))
    assert _run().scored_texts == 1


def test_unknown_fallback_value_aborts_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    monkeypatch.setenv("SRC_LLM_FALLBACK", "none")
    monkeypatch.setattr(scorer, "score", _score_setup_error)
    with pytest.raises(llm.LLMSetupError):
        _run()
    assert "unknown SRC_LLM_FALLBACK" in caplog.text


def test_unexpected_error_after_scoring_closes_run(monkeypatch):
    published = []
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: published.append(1))

    def boom():
        raise RuntimeError("browser")
    monkeypatch.setattr(pipeline.render, "close_browser", boom)
    with pytest.raises(RuntimeError, match="browser"):
        _run()
    assert published == [1]
    status, errors, finished = _status(_only_run())
    assert status == "failed" and errors == {"run": "RuntimeError"} and finished is not None


def test_keyboard_interrupt_closes_run(monkeypatch):
    published = []
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: published.append(1))

    def stop():
        raise KeyboardInterrupt
    monkeypatch.setattr(pipeline.render, "close_browser", stop)
    with pytest.raises(KeyboardInterrupt):
        _run()
    assert published == [1]
    assert _status(_only_run())[0] == "failed"


def test_finish_error_does_not_mask_original(monkeypatch):
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(scorer, "score", _score_setup_error)
    monkeypatch.delenv("SRC_LLM_FALLBACK", raising=False)

    def broken(*a, **k):
        raise RuntimeError("db locked")
    monkeypatch.setattr(db, "query_df", broken)
    with pytest.raises(llm.LLMSetupError):
        _run()


def test_write_error_still_publishes_snapshot(monkeypatch):
    published = []
    monkeypatch.setattr(db, "publish_snapshot", lambda *a, **k: published.append(1))
    real = db.execute

    def execute(sql, *a, **k):
        if sql.startswith("UPDATE runs"):
            raise RuntimeError("db locked")
        return real(sql, *a, **k)
    monkeypatch.setattr(db, "execute", execute)
    _run()
    assert published == [1]


def test_n_failed_counts_only_assets():
    report = pipeline.RunReport(run_id="r", scope="s", errors={"stock:X": "e", "snapshot": "e", "scoring_fallback": "e"})
    db.execute("INSERT INTO runs VALUES (?, ?, NULL, ?, 'running', ?, 0, NULL)", ["r", utcnow(), "s", 1])
    pipeline._finish(report, time.time())
    assert db.query_df("SELECT n_failed FROM runs WHERE run_id = 'r'").iloc[0]["n_failed"] == 1
