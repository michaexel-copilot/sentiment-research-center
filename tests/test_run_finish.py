"""Run completion: snapshot failure, LLM setup abort, opt-in VADER fallback, CLI exit code. No network, no LLM."""

import json

import pytest
from typer.testing import CliRunner

from src_center import cli, pipeline
from src_center.models import Asset
from src_center.nlp import llm, scorer
from src_center.storage import db
from test_llm_path import _seed_texts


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


@pytest.mark.parametrize("key,code", [("snapshot", 1), ("scoring", 1), ("stock:X", 0), ("scoring_fallback", 0)])
def test_cli_exit_code(monkeypatch, key, code):
    report = pipeline.RunReport(run_id="r", scope="s", errors={key: "boom"})
    monkeypatch.setattr(cli, "_setup", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: report)
    from src_center.universe import builders
    monkeypatch.setattr(builders, "resolve", lambda s, c=None: Asset("NVDA", "NVIDIA", "stock"))
    result = CliRunner().invoke(cli.app, ["run", "-a", "NVDA"])
    assert result.exit_code == code
