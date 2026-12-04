"""News sentiment per ticker, scored by Claude Haiku.

Status: **logged only**. Scores are stored in ``paper_trading.db`` and shown in
Telegram / the dashboard, but they do not change any trade. Free news sources
have no history, so sentiment can't be backtested yet. Once a few months are
logged, run ``python sentiment.py --evaluate`` to test whether it predicts
5-day returns before wiring it into signals.

Credentials: ``ANTHROPIC_API_KEY`` (GitHub secret in CI) or a local
``ant auth login`` profile. Without credentials, sentiment is skipped and
trading continues as normal.
"""
import argparse
import math
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel

try:
    import anthropic
except ImportError:  # sentiment is optional; trading works without it
    anthropic = None

MODEL = "claude-haiku-5-5"
MAX_HEADLINES = 15
MAX_AGE_DAYS = 3  # ignore headlines older than this
DB_PATH = "paper_trading.db"

SYSTEM_PROMPT = """You assess financial news for a short-term stock trading system.

You'll get a stock ticker and recent headlines from a news feed. The feed often
attaches articles that only mention the company in passing or are really about a
competitor, so judge relevance carefully.

For each headline:
- relevant: true only if the article is materially about this company's business,
  earnings, products, management, legal/regulatory position, or its stock. False
  for articles mainly about another company, the market in general, or listicles
  that merely mention the ticker.
- sentiment: the likely effect on this stock's price over the next week, from
  -1.0 (clearly negative) through 0.0 (neutral or unclear) to 1.0 (clearly
  positive). Judge the news itself, not the article's tone; old or already-priced
  news is close to 0. Use 0.0 for irrelevant headlines.

Also give a one-sentence summary of the overall news picture for the stock
(or "No material company news." if nothing is relevant)."""


class ScoredHeadline(BaseModel):
    index: int
    relevant: bool
    sentiment: float


class NewsAssessment(BaseModel):
    headlines: list[ScoredHeadline]
    summary: str


# ── Database ───────────────────────────────────────────────────────────────────

def init_sentiment_db(db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        # Every headline seen, with its score: lets history be re-scored later.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS headlines (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker      TEXT NOT NULL,
                published   TEXT,
                title       TEXT NOT NULL,
                summary     TEXT,
                publisher   TEXT,
                relevant    INTEGER,
                sentiment   REAL,
                model       TEXT,
                scored_on   TEXT,
                UNIQUE (ticker, title)
            )
        """)
        # One row per ticker per run: the aggregate that would feed a model.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sentiment_log (
                date        TEXT NOT NULL,
                ticker      TEXT NOT NULL,
                as_of       TEXT,
                sentiment   REAL,
                n_headlines INTEGER,
                n_relevant  INTEGER,
                summary     TEXT,
                PRIMARY KEY (date, ticker)
            )
        """)


def _known_scores(ticker: str, db_path: str) -> dict[str, dict]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT title, relevant, sentiment FROM headlines "
            "WHERE ticker=? AND sentiment IS NOT NULL",
            (ticker,),
        ).fetchall()
    return {r["title"]: {"relevant": bool(r["relevant"]), "sentiment": r["sentiment"]} for r in rows}


def _last_summary(ticker: str, db_path: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT summary FROM sentiment_log WHERE ticker=? AND summary != '' "
            "ORDER BY date DESC LIMIT 1",
            (ticker,),
        ).fetchone()
    return row[0] if row else ""


def _store_headlines(ticker: str, items: list[dict], db_path: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        for h in items:
            conn.execute(
                """INSERT INTO headlines
                   (ticker, published, title, summary, publisher, relevant, sentiment, model, scored_on)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (ticker, title) DO NOTHING""",
                (ticker, h["published"], h["title"], h["summary"], h["publisher"],
                 int(h["relevant"]), h["sentiment"], MODEL, now),
            )


# ── News ───────────────────────────────────────────────────────────────────────

def fetch_headlines(ticker: str, max_items: int = MAX_HEADLINES, max_age_days: int = MAX_AGE_DAYS) -> list[dict]:
    """Recent headlines from Yahoo Finance via yfinance (latest ~10, no history)."""
    try:
        raw = yf.Ticker(ticker).news or []
    except Exception:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    items, seen = [], set()
    for art in raw:
        c = art.get("content", art)
        title = (c.get("title") or "").strip()
        if not title or title in seen:
            continue
        published = c.get("pubDate") or c.get("displayTime")
        try:
            ts = pd.Timestamp(published).tz_convert("UTC") if published else None
        except Exception:
            ts = None
        if ts is not None and ts < cutoff:
            continue
        seen.add(title)
        items.append({
            "title": title,
            "summary": (c.get("summary") or c.get("description") or "").strip(),
            "publisher": ((c.get("provider") or {}).get("displayName") or ""),
            "published": ts.isoformat() if ts is not None else None,
        })
    return items[:max_items]


# ── Scoring ────────────────────────────────────────────────────────────────────

def _format_prompt(ticker: str, items: list[dict]) -> str:
    lines = [f"Ticker: {ticker}", "", "Headlines:"]
    for i, h in enumerate(items):
        meta = ", ".join(x for x in (h["publisher"], h["published"]) if x)
        lines.append(f"[{i}] {h['title']}" + (f" ({meta})" if meta else ""))
        if h["summary"]:
            lines.append(f"    {h['summary'][:400]}")
    return "\n".join(lines)


def score_headlines(client, ticker: str, items: list[dict]) -> tuple[list[dict], str]:
    """Ask Claude to score each headline. Returns (items with scores, summary)."""
    response = client.messages.parse(
        model=MODEL,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _format_prompt(ticker, items)}],
        output_format=NewsAssessment,
        output_config={"effort": "low"},
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"no assessment returned (stop_reason={response.stop_reason})")
    result = response.parsed_output
    by_index = {h.index: h for h in result.headlines}
    scored = []
    for i, h in enumerate(items):
        s = by_index.get(i)
        if s is None:
            continue
        sentiment = float(np.clip(s.sentiment, -1.0, 1.0)) if math.isfinite(s.sentiment) else 0.0
        scored.append({**h, "relevant": bool(s.relevant), "sentiment": sentiment if s.relevant else 0.0})
    return scored, result.summary.strip()


def aggregate(scored: list[dict]) -> tuple[float, int]:
    """Mean sentiment of relevant headlines; NaN if none are relevant."""
    rel = [h["sentiment"] for h in scored if h["relevant"]]
    return (float(np.mean(rel)) if rel else float("nan")), len(rel)


def _make_client():
    if anthropic is None:
        print("  [sentiment] anthropic package not installed — skipping")
        return None
    return anthropic.Anthropic()


class _NoCredentials(Exception):
    pass


def _score_ticker(client, ticker: str, items: list[dict], db_path: str) -> tuple[list[dict], str]:
    """Score a ticker's headlines, reusing stored scores when nothing is new.

    If any headline is new, the whole current set goes to Claude so the summary
    covers all of it; only new headlines are stored. Each headline's stored score
    is never overwritten, so the log stays consistent over time.
    """
    known = _known_scores(ticker, db_path)
    if all(h["title"] in known for h in items):
        return [{**h, **known[h["title"]]} for h in items], _last_summary(ticker, db_path)
    try:
        scored, summary = score_headlines(client, ticker, items)
    except TypeError as e:  # SDK raises this when no credentials are configured
        if "authentication" in str(e).lower():
            raise _NoCredentials(str(e)) from e
        raise
    _store_headlines(ticker, [h for h in scored if h["title"] not in known], db_path)
    return scored, summary


def get_sentiment(
    tickers: list[str],
    db_path: str = DB_PATH,
    run_date: "str | None" = None,
    as_of: "dict[str, str] | None" = None,
    client=None,
) -> pd.DataFrame:
    """Score news for each ticker, log it, and return one row per ticker.

    Never raises for API or credential problems: affected tickers get a NaN
    sentiment so the trading run carries on.
    """
    columns = ["ticker", "sentiment", "n_headlines", "n_relevant", "news_summary"]
    init_sentiment_db(db_path)
    run_date = run_date or datetime.now(timezone.utc).date().isoformat()
    as_of = as_of or {}
    client = client if client is not None else _make_client()
    rows = []

    for ticker in tickers:
        row = {"ticker": ticker, "sentiment": float("nan"), "n_headlines": 0, "n_relevant": 0, "news_summary": ""}
        rows.append(row)
        if client is None:
            continue
        items = fetch_headlines(ticker)
        row["n_headlines"] = len(items)
        if not items:
            continue

        try:
            scored, summary = _score_ticker(client, ticker, items, db_path)
        except (_NoCredentials, anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            print(f"  [sentiment] no usable Claude credentials ({e.__class__.__name__}) — skipping sentiment")
            client = None
            continue
        except anthropic.APIError as e:
            print(f"  [{ticker}] sentiment failed — {e.__class__.__name__}: {e}")
            continue
        except RuntimeError as e:
            print(f"  [{ticker}] sentiment failed — {e}")
            continue

        score, n_rel = aggregate(scored)
        row.update(sentiment=score, n_relevant=n_rel, news_summary=summary)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO sentiment_log
                   (date, ticker, as_of, sentiment, n_headlines, n_relevant, summary)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (run_date, ticker, as_of.get(ticker), None if math.isnan(score) else score,
                 len(items), n_rel, summary),
            )

    return pd.DataFrame(rows, columns=columns)


# ── Evaluation (run once months of history exist) ─────────────────────────────

def evaluate(db_path: str = DB_PATH, horizon: int = 5) -> "pd.DataFrame | None":
    """Does logged sentiment predict the next ``horizon``-day return?

    For each logged (ticker, as_of) the forward return runs from the next
    session's open (when a trade would enter) to the close ``horizon`` bars later.
    """
    from scipy.stats import spearmanr

    from features import fetch_prices

    with sqlite3.connect(db_path) as conn:
        log = pd.read_sql_query(
            "SELECT * FROM sentiment_log WHERE sentiment IS NOT NULL AND as_of IS NOT NULL", conn
        )
    if log.empty:
        print("No sentiment logged yet.")
        return None

    log["fwd_ret"] = np.nan
    for ticker, grp in log.groupby("ticker"):
        try:
            px = fetch_prices(ticker, period_days=400)
        except Exception:
            continue
        for i, r in grp.iterrows():
            after = px[px.index > pd.Timestamp(r["as_of"])]
            if len(after) >= horizon:
                log.at[i, "fwd_ret"] = after["Close"].iloc[horizon - 1] / after["Open"].iloc[0] - 1
    df = log.dropna(subset=["fwd_ret"])

    print(f"{len(df)} scored observations with a known {horizon}-day outcome "
          f"({df['ticker'].nunique()} tickers, {df['date'].nunique()} days)")
    if len(df) < 200:
        print("Not enough history yet for a reliable answer — aim for 200+ observations "
              "(about 3 months of daily runs across 20 tickers, counting only days with news).")
    if len(df) < 10:
        return df

    ic, p = spearmanr(df["sentiment"], df["fwd_ret"])
    print(f"Rank correlation (IC) between sentiment and forward return: {ic:+.3f}  (p={p:.3f})")
    buckets = pd.cut(df["sentiment"], [-1.01, -0.2, 0.2, 1.01], labels=["negative", "neutral", "positive"])
    table = df.groupby(buckets, observed=True)["fwd_ret"].agg(["count", "mean", lambda s: (s > 0).mean()])
    table.columns = ["n", "avg_fwd_return", "hit_rate"]
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="News sentiment (Claude Haiku)")
    parser.add_argument("--tickers", nargs="+", help="Score these tickers now and print the result")
    parser.add_argument("--evaluate", action="store_true", help="Test logged sentiment against forward returns")
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.db)
    elif args.tickers:
        out = get_sentiment(args.tickers, db_path=args.db)
        with pd.option_context("display.max_colwidth", 100, "display.width", 200):
            print(out.to_string(index=False))
    else:
        parser.print_help()
