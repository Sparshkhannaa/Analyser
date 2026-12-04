import math
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import anthropic
import httpx2
import pandas as pd
import pytest

from sentiment import NewsAssessment, ScoredHeadline


def _items(*titles):
    return [{"title": t, "summary": "", "publisher": "Wire", "published": "2026-12-03T12:00:00+00:00"}
            for t in titles]


class FakeClient:
    """Stands in for anthropic.Anthropic(); returns a canned NewsAssessment."""

    def __init__(self, scores=None, summary="Mixed news.", error=None, stop_reason="end_turn"):
        self.scores = scores or {}
        self.summary = summary
        self.error = error
        self.stop_reason = stop_reason
        self.calls = []
        self.messages = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        prompt = kwargs["messages"][0]["content"]
        headlines = [
            ScoredHeadline(index=i, relevant=rel, sentiment=s)
            for i, (title, (rel, s)) in enumerate(self.scores.items())
            if title in prompt
        ]
        parsed = None if self.stop_reason == "refusal" else NewsAssessment(headlines=headlines, summary=self.summary)
        return SimpleNamespace(stop_reason=self.stop_reason, parsed_output=parsed)


def _run(tmp_path, client, items_by_ticker, **kw):
    """Run get_sentiment with the (paid, optional) Claude scorer on a fake client."""
    from sentiment import ClaudeScorer
    return _run_scorer(tmp_path, ClaudeScorer(client), items_by_ticker, **kw)


def _run_scorer(tmp_path, scorer, items_by_ticker, **kw):
    from sentiment import get_sentiment
    with patch("sentiment.fetch_headlines", side_effect=lambda t: items_by_ticker.get(t, [])):
        return get_sentiment(list(items_by_ticker), db_path=str(tmp_path / "s.db"), scorer=scorer,
                             run_date="2026-12-03", **kw)


def test_irrelevant_headlines_are_excluded_from_score(tmp_path):
    client = FakeClient({"Apple beats": (True, 0.8), "Meta phone": (False, -0.9), "Apple probe": (True, -0.2)})
    out = _run(tmp_path, client, {"AAPL": _items("Apple beats", "Meta phone", "Apple probe")})

    row = out.iloc[0]
    assert row["sentiment"] == pytest.approx(0.3)  # mean of 0.8 and -0.2
    assert row["n_relevant"] == 2
    assert row["n_headlines"] == 3
    assert row["news_summary"] == "Mixed news."


def test_request_uses_haiku_with_structured_output(tmp_path):
    client = FakeClient({"Apple beats": (True, 0.5)})
    _run(tmp_path, client, {"AAPL": _items("Apple beats")})

    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["output_format"] is NewsAssessment
    assert "AAPL" in call["messages"][0]["content"]


def test_scores_are_clipped_to_unit_range(tmp_path):
    client = FakeClient({"Huge news": (True, 7.0)})
    out = _run(tmp_path, client, {"AAPL": _items("Huge news")})
    assert out.iloc[0]["sentiment"] == pytest.approx(1.0)


def test_already_scored_headlines_are_not_resent(tmp_path):
    client = FakeClient({"Apple beats": (True, 0.6)})
    _run(tmp_path, client, {"AAPL": _items("Apple beats")})
    out = _run(tmp_path, client, {"AAPL": _items("Apple beats")})

    assert len(client.calls) == 1
    assert out.iloc[0]["sentiment"] == pytest.approx(0.6)
    assert out.iloc[0]["news_summary"] == "Mixed news."


def test_sentiment_is_logged_with_signal_bar_date(tmp_path):
    client = FakeClient({"Apple beats": (True, 0.4)})
    _run(tmp_path, client, {"AAPL": _items("Apple beats")}, as_of={"AAPL": "2026-12-02"})

    with sqlite3.connect(tmp_path / "s.db") as conn:
        row = conn.execute("SELECT date, ticker, as_of, sentiment, n_relevant FROM sentiment_log").fetchone()
        stored = conn.execute("SELECT title, relevant, sentiment, model FROM headlines").fetchone()
    assert row == ("2026-12-03", "AAPL", "2026-12-02", pytest.approx(0.4), 1)
    assert stored == ("Apple beats", 1, pytest.approx(0.4), "claude-haiku-5-5")


def test_missing_credentials_skip_sentiment_without_raising(tmp_path):
    err = TypeError("Could not resolve authentication method. Expected one of api_key ...")
    client = FakeClient(error=err)
    out = _run(tmp_path, client, {"AAPL": _items("a"), "MSFT": _items("b")})

    assert out["sentiment"].isna().all()
    assert len(client.calls) == 1  # stops trying after the first credential failure


def test_api_error_on_one_ticker_does_not_stop_others(tmp_path):
    class FlakyClient(FakeClient):
        def parse(self, **kwargs):
            if "AAPL" in kwargs["messages"][0]["content"]:
                raise anthropic.APIConnectionError(
                    message="boom", request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
            return super().parse(**kwargs)

    client = FlakyClient({"MSFT news": (True, 0.5)})
    out = _run(tmp_path, client, {"AAPL": _items("AAPL news"), "MSFT": _items("MSFT news")}).set_index("ticker")

    assert math.isnan(out.loc["AAPL", "sentiment"])
    assert out.loc["MSFT", "sentiment"] == pytest.approx(0.5)


def test_refusal_leaves_sentiment_empty(tmp_path):
    client = FakeClient({"x": (True, 0.5)}, stop_reason="refusal")
    out = _run(tmp_path, client, {"AAPL": _items("x")})
    assert math.isnan(out.iloc[0]["sentiment"])


def test_no_headlines_means_no_api_call(tmp_path):
    client = FakeClient()
    out = _run(tmp_path, client, {"AAPL": []})
    assert client.calls == []
    assert math.isnan(out.iloc[0]["sentiment"])


def test_no_relevant_headlines_gives_nan_not_zero(tmp_path):
    client = FakeClient({"Other co": (False, 0.0)}, summary="No material company news.")
    out = _run(tmp_path, client, {"AAPL": _items("Other co")})
    assert math.isnan(out.iloc[0]["sentiment"])
    assert out.iloc[0]["n_relevant"] == 0


# ── FinBERT (free default) ─────────────────────────────────────────────────────

class FakePipe:
    """Stands in for the transformers FinBERT pipeline: keyword-driven labels."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kw):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            pos, neg = (0.9, 0.05) if "beats" in t else (0.05, 0.9) if "probe" in t else (0.1, 0.1)
            out.append([{"label": "positive", "score": pos}, {"label": "negative", "score": neg},
                        {"label": "neutral", "score": 1 - pos - neg}])
        return out


def test_finbert_scores_only_headlines_that_name_the_company(tmp_path):
    from sentiment import FinbertScorer

    pipe = FakePipe()
    items = _items(
        "Apple beats estimates",                          # relevant, positive
        "Regulators open probe into Apple App Store",     # relevant, negative
        "Meta beats on ad revenue",                       # about another company
        "Stocks rise as Fed holds",                       # market news, not Apple
    )
    out = _run_scorer(tmp_path, FinbertScorer(pipe=pipe), {"AAPL": items})

    assert pipe.calls == [[
        "Apple beats estimates", "Regulators open probe into Apple App Store",
    ]]
    row = out.iloc[0]
    assert row["n_relevant"] == 2
    assert row["sentiment"] == pytest.approx(((0.9 - 0.05) + (0.05 - 0.9)) / 2)
    assert "2 of 4 headlines name AAPL" in row["news_summary"]


def test_finbert_no_relevant_headlines_skips_model(tmp_path):
    from sentiment import FinbertScorer

    pipe = FakePipe()
    out = _run_scorer(tmp_path, FinbertScorer(pipe=pipe), {"AAPL": _items("Meta beats on ad revenue")})
    assert pipe.calls == []
    assert math.isnan(out.iloc[0]["sentiment"])
    assert out.iloc[0]["news_summary"] == "No recent headlines name AAPL."


def test_finbert_reuses_stored_scores(tmp_path):
    from sentiment import FinbertScorer

    pipe = FakePipe()
    scorer = FinbertScorer(pipe=pipe)
    _run_scorer(tmp_path, scorer, {"AAPL": _items("Apple beats estimates")})
    out = _run_scorer(tmp_path, scorer, {"AAPL": _items("Apple beats estimates")})
    assert len(pipe.calls) == 1
    assert out.iloc[0]["sentiment"] == pytest.approx(0.85)


def test_missing_transformers_skips_sentiment(tmp_path, monkeypatch):
    import builtins
    from sentiment import FinbertScorer

    real_import = builtins.__import__

    def no_transformers(name, *a, **kw):
        if name.startswith("transformers"):
            raise ImportError("No module named 'transformers'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_transformers)
    out = _run_scorer(tmp_path, FinbertScorer(), {"AAPL": _items("Apple beats"), "MSFT": _items("Microsoft beats")})
    assert out["sentiment"].isna().all()


@pytest.mark.parametrize("ticker,title,expected", [
    ("NVDA", "Nvidia's CEO testifies", True),
    ("NVDA", "Jensen Huang faces the Senate", True),
    ("JPM", "JPMorgan Chase (JPM) hit by cyber incident", True),
    ("JPM", "Investors Chase yield as rates climb", False),
    ("XOM", "How Big Could ExxonMobil's Next Fall Be?", True),
    ("XOM", "Why Oil Stocks Will Be the Anti-Tech Trade", False),
    ("META", "Metaverse spending slows", False),
    ("SPY", "S&P 500 hits record", True),
    ("AMD", "AMD unveils new chip", True),
])
def test_mentions_company(ticker, title, expected):
    from sentiment import company_aliases, mentions_company
    assert mentions_company(title, company_aliases(ticker)) is expected


def test_make_scorer_defaults_to_free_finbert(monkeypatch):
    from sentiment import FinbertScorer, make_scorer
    monkeypatch.delenv("SENTIMENT_BACKEND", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-be-used")
    assert isinstance(make_scorer(), FinbertScorer)
    assert make_scorer("off") is None


# ── Alerts ─────────────────────────────────────────────────────────────────────

def _scan_row(**kw):
    base = {"ticker": "AAPL", "prob": 0.6, "signal": 1, "regime_ok": True, "near_earnings": False}
    return {**base, **kw}


def test_alert_shows_news_tag_and_escapes_summary():
    from alerts import format_daily_message

    df = pd.DataFrame([_scan_row(sentiment=0.7, news_summary="Q3 beat_estimates *strongly* [record]")])
    msg = format_daily_message(df, [], [], [], "2026-12-03")

    assert "news +0.7" in msg
    assert "Notable news" in msg
    assert r"beat\_estimates \*strongly\* \[record]" in msg


def test_alert_without_sentiment_is_unchanged():
    from alerts import format_daily_message

    df = pd.DataFrame([_scan_row(sentiment=float("nan"), news_summary="")])
    msg = format_daily_message(df, [], [], [], "2026-12-03")
    assert "news" not in msg.lower()


# ── Trader integration ─────────────────────────────────────────────────────────

def test_trader_survives_sentiment_crash(tmp_path):
    from datetime import date
    import numpy as np
    from trader import run_daily

    dates = pd.bdate_range("2026-04-01", periods=30)
    bars = pd.DataFrame({"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0}, index=dates)
    scan_df = pd.DataFrame([_scan_row(close=100.0, sma_200=90.0, stop_pct=0.04,
                                      as_of=dates[-1].date().isoformat())])

    with patch("trader.scan", return_value=scan_df), \
         patch("trader.fetch_prices", return_value=bars), \
         patch("trader.send_telegram", return_value=True), \
         patch("trader.get_sentiment", side_effect=RuntimeError("network down")):
        out = run_daily(tickers=["AAPL"], db_path=str(tmp_path / "t.db"), today=date(2026, 5, 13))

    assert len(out) == 1
    assert int(out["signal"].iloc[0]) == 1  # trading decision unaffected


def test_trader_attaches_sentiment_but_does_not_change_signals(tmp_path):
    from datetime import date
    from db import get_pending
    from trader import run_daily

    dates = pd.bdate_range("2026-04-01", periods=30)
    bars = pd.DataFrame({"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0}, index=dates)
    scan_df = pd.DataFrame([_scan_row(close=100.0, sma_200=90.0, stop_pct=0.04,
                                      as_of=dates[-1].date().isoformat())])
    sent = pd.DataFrame([{"ticker": "AAPL", "sentiment": -0.9, "n_headlines": 3, "n_relevant": 2,
                          "news_summary": "Bad news."}])
    db = str(tmp_path / "t.db")

    with patch("trader.scan", return_value=scan_df), \
         patch("trader.fetch_prices", return_value=bars), \
         patch("trader.send_telegram", return_value=True), \
         patch("trader.get_sentiment", return_value=sent):
        out = run_daily(tickers=["AAPL"], db_path=db, today=date(2026, 5, 13))

    assert out.iloc[0]["sentiment"] == pytest.approx(-0.9)
    assert [p["ticker"] for p in get_pending(db)] == ["AAPL"]  # strongly negative news, still queued
