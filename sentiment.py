"""News sentiment per ticker.

Status: **logged only**. Scores are stored in ``paper_trading.db`` and shown in
Telegram / the dashboard, but they do not change any trade. Free news sources
have no history, so sentiment can't be backtested yet. Once a few months are
logged, run ``python sentiment.py --evaluate`` to test whether it predicts
5-day returns before wiring it into signals.

Scorers (choose with the ``SENTIMENT_BACKEND`` environment variable):

* ``finbert`` (default, free): ProsusAI/finbert, a finance-tuned model that runs
  locally on CPU. Needs ``torch`` + ``transformers``; downloads ~420 MB once.
  A headline counts only if it names the company (see ``COMPANY_ALIASES``),
  because the Yahoo feed attaches plenty of articles about other companies.
* ``claude`` (optional, paid API): Claude Haiku judges relevance itself and
  writes a summary. Needs ``ANTHROPIC_API_KEY``. A Claude Pro subscription does
  not cover API usage.
* ``off``: skip sentiment.

If the chosen scorer can't run (missing packages, no credentials), sentiment is
skipped and trading continues as normal.
"""
import argparse
import math
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel

MAX_HEADLINES = 15
MAX_AGE_DAYS = 3  # ignore headlines older than this
DB_PATH = "paper_trading.db"


class ScorerUnavailable(Exception):
    """The scorer can't run at all this session (packages or credentials missing)."""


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
                model       TEXT NOT NULL,
                scored_on   TEXT,
                UNIQUE (ticker, title, model)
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
                model       TEXT,
                PRIMARY KEY (date, ticker)
            )
        """)


def _known_scores(ticker: str, model: str, db_path: str) -> dict[str, dict]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT title, relevant, sentiment FROM headlines "
            "WHERE ticker=? AND model=? AND sentiment IS NOT NULL",
            (ticker, model),
        ).fetchall()
    return {r["title"]: {"relevant": bool(r["relevant"]), "sentiment": r["sentiment"]} for r in rows}


def _last_summary(ticker: str, model: str, db_path: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT summary FROM sentiment_log WHERE ticker=? AND model=? AND summary != '' "
            "ORDER BY date DESC LIMIT 1",
            (ticker, model),
        ).fetchone()
    return row[0] if row else ""


def _store_headlines(ticker: str, items: list[dict], model: str, db_path: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        for h in items:
            conn.execute(
                """INSERT INTO headlines
                   (ticker, published, title, summary, publisher, relevant, sentiment, model, scored_on)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (ticker, title, model) DO NOTHING""",
                (ticker, h["published"], h["title"], h["summary"], h["publisher"],
                 int(h["relevant"]), h["sentiment"], model, now),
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


# ── Relevance (used by the FinBERT scorer) ─────────────────────────────────────

# Names a headline must contain (case-sensitive, whole words) to count for a
# ticker. Ambiguous words are left out on purpose: "Chase" (a common verb in
# title-case headlines) or "Strategy". Index ETFs count market-wide news.
COMPANY_ALIASES = {
    "SPY": ["S&P 500", "S&P", "Wall Street", "Stocks", "stocks", "Stock Market", "stock market", "Dow", "Fed"],
    "QQQ": ["Nasdaq", "Tech Stocks", "tech stocks", "Wall Street", "Stocks", "stocks", "Stock Market"],
    "AAPL": ["Apple", "iPhone", "Tim Cook"],
    "MSFT": ["Microsoft", "Azure", "Nadella"],
    "NVDA": ["Nvidia", "NVIDIA", "Jensen Huang", "Huang"],
    "TSLA": ["Tesla", "Musk"],
    "AMZN": ["Amazon", "AWS", "Jassy"],
    "GOOGL": ["Google", "Alphabet", "GOOG", "YouTube", "Waymo", "Pichai"],
    "META": ["Meta", "Facebook", "Instagram", "WhatsApp", "Zuckerberg"],
    "AMD": ["Advanced Micro", "Lisa Su"],
    "NFLX": ["Netflix"],
    "JPM": ["JPMorgan", "JP Morgan", "J.P. Morgan", "Dimon"],
    "V": ["Visa"],
    "UNH": ["UnitedHealth", "Optum"],
    "XOM": ["Exxon", "ExxonMobil", "Exxon Mobil"],
    "BABA": ["Alibaba"],
    "COIN": ["Coinbase"],
    "PLTR": ["Palantir"],
    "SMCI": ["Super Micro", "Supermicro"],
    "MSTR": ["MicroStrategy", "Saylor"],
}

_NAME_SUFFIXES = re.compile(
    r"[,.]?\s+(Inc|Incorporated|Corp|Corporation|Company|Co|Holdings|Group|plc|PLC|Ltd|Limited|"
    r"N\.V|S\.A|AG|SE|Class [A-C]|Common Stock)\.?$"
)
_alias_cache: dict[str, list[str]] = {}


def company_aliases(ticker: str) -> list[str]:
    """Words that identify the company in a headline (ticker symbol always included)."""
    if ticker in _alias_cache:
        return _alias_cache[ticker]
    names = list(COMPANY_ALIASES.get(ticker, []))
    if not names:  # unknown ticker: derive from Yahoo's company name
        try:
            name = (yf.Ticker(ticker).info or {}).get("shortName") or ""
        except Exception:
            name = ""
        while name and _NAME_SUFFIXES.search(name):
            name = _NAME_SUFFIXES.sub("", name).strip()
        if name:
            names.append(name)
            first = name.split()[0]
            if len(first) >= 4 and first != name:
                names.append(first)
    if len(ticker) >= 2:
        names.append(ticker)
    _alias_cache[ticker] = names
    return names


def mentions_company(title: str, aliases: list[str]) -> bool:
    return any(re.search(rf"(?<![\w&]){re.escape(a)}(?![\w&])", title) for a in aliases)


# ── Scorers ────────────────────────────────────────────────────────────────────

def _clip(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0)) if math.isfinite(x) else 0.0


def _rule_summary(ticker: str, scored: list[dict]) -> str:
    rel = [h for h in scored if h["relevant"]]
    if not rel:
        return f"No recent headlines name {ticker}."
    mean = np.mean([h["sentiment"] for h in rel])
    pool = [h for h in rel if np.sign(h["sentiment"]) == np.sign(mean)] or rel
    top = max(pool, key=lambda h: abs(h["sentiment"]))
    return f"{len(rel)} of {len(scored)} headlines name {ticker}; strongest: “{top['title']}” ({top['sentiment']:+.1f})"


class FinbertScorer:
    """Free, local finance sentiment model (ProsusAI/finbert, ~420 MB, CPU)."""

    name = "ProsusAI/finbert"

    def __init__(self, pipe=None):
        self._pipe = pipe

    def _pipeline(self):
        if self._pipe is None:
            try:
                from transformers import pipeline
                from transformers.utils import logging as hf_logging
            except ImportError as e:
                raise ScorerUnavailable("transformers/torch not installed") from e
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
            try:
                self._pipe = pipeline("text-classification", model=self.name, top_k=None)
            except Exception as e:  # download blocked, disk full, ...
                raise ScorerUnavailable(f"could not load {self.name}: {e}") from e
        return self._pipe

    def score(self, ticker: str, items: list[dict]) -> tuple[list[dict], str]:
        aliases = company_aliases(ticker)
        scored = [{**h, "relevant": mentions_company(h["title"], aliases), "sentiment": 0.0} for h in items]
        rel = [h for h in scored if h["relevant"]]
        if rel:
            texts = [f"{h['title']}. {h['summary'][:300]}".strip(". ") for h in rel]
            outputs = self._pipeline()(texts, truncation=True, batch_size=16)
            for h, out in zip(rel, outputs):
                p = {d["label"].lower(): d["score"] for d in out}
                h["sentiment"] = _clip(p.get("positive", 0.0) - p.get("negative", 0.0))
        return scored, _rule_summary(ticker, scored)


CLAUDE_MODEL = "claude-haiku-5-5"

CLAUDE_SYSTEM_PROMPT = """You assess financial news for a short-term stock trading system.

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


def _format_prompt(ticker: str, items: list[dict]) -> str:
    lines = [f"Ticker: {ticker}", "", "Headlines:"]
    for i, h in enumerate(items):
        meta = ", ".join(x for x in (h["publisher"], h["published"]) if x)
        lines.append(f"[{i}] {h['title']}" + (f" ({meta})" if meta else ""))
        if h["summary"]:
            lines.append(f"    {h['summary'][:400]}")
    return "\n".join(lines)


class ClaudeScorer:
    """Optional paid scorer: Claude Haiku via the Anthropic API."""

    name = CLAUDE_MODEL

    def __init__(self, client=None):
        try:
            import anthropic
        except ImportError as e:
            raise ScorerUnavailable("anthropic package not installed") from e
        self._anthropic = anthropic
        self._client = client if client is not None else anthropic.Anthropic()

    def score(self, ticker: str, items: list[dict]) -> tuple[list[dict], str]:
        a = self._anthropic
        try:
            response = self._client.messages.parse(
                model=CLAUDE_MODEL,
                max_tokens=2048,
                system=CLAUDE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": _format_prompt(ticker, items)}],
                output_format=NewsAssessment,
                output_config={"effort": "low"},
            )
        except (a.AuthenticationError, a.PermissionDeniedError) as e:
            raise ScorerUnavailable(f"Claude rejected the credentials ({e.__class__.__name__})") from e
        except TypeError as e:  # raised by the SDK when no credentials are configured
            if "authentication" in str(e).lower():
                raise ScorerUnavailable("no Claude credentials configured") from e
            raise
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"no assessment returned (stop_reason={response.stop_reason})")
        result = response.parsed_output
        by_index = {h.index: h for h in result.headlines}
        scored = []
        for i, h in enumerate(items):
            s = by_index.get(i)
            if s is not None:
                scored.append({**h, "relevant": bool(s.relevant),
                               "sentiment": _clip(s.sentiment) if s.relevant else 0.0})
        return scored, result.summary.strip()


def make_scorer(backend: "str | None" = None):
    """Build the configured scorer, or return None if sentiment is off/unavailable."""
    backend = (backend or os.getenv("SENTIMENT_BACKEND") or "finbert").strip().lower()
    if backend == "off":
        return None
    try:
        if backend == "claude":
            return ClaudeScorer()
        if backend == "finbert":
            return FinbertScorer()
    except ScorerUnavailable as e:
        print(f"  [sentiment] {backend} unavailable ({e}) — skipping sentiment")
        return None
    print(f"  [sentiment] unknown SENTIMENT_BACKEND={backend!r} — skipping sentiment")
    return None


# ── Pipeline ───────────────────────────────────────────────────────────────────

def aggregate(scored: list[dict]) -> tuple[float, int]:
    """Mean sentiment of relevant headlines; NaN if none are relevant."""
    rel = [h["sentiment"] for h in scored if h["relevant"]]
    return (float(np.mean(rel)) if rel else float("nan")), len(rel)


def _score_ticker(scorer, ticker: str, items: list[dict], db_path: str) -> tuple[list[dict], str]:
    """Score a ticker's headlines, reusing stored scores when nothing is new.

    If any headline is new, the whole current set is scored so the summary
    covers all of it; only new headlines are stored. A headline's stored score is
    never overwritten, so the log stays consistent over time.
    """
    known = _known_scores(ticker, scorer.name, db_path)
    if all(h["title"] in known for h in items):
        return [{**h, **known[h["title"]]} for h in items], _last_summary(ticker, scorer.name, db_path)
    scored, summary = scorer.score(ticker, items)
    _store_headlines(ticker, [h for h in scored if h["title"] not in known], scorer.name, db_path)
    return scored, summary


def get_sentiment(
    tickers: list[str],
    db_path: str = DB_PATH,
    run_date: "str | None" = None,
    as_of: "dict[str, str] | None" = None,
    scorer="auto",
) -> pd.DataFrame:
    """Score news for each ticker, log it, and return one row per ticker.

    Never raises for scorer problems: affected tickers get a NaN sentiment so
    the trading run carries on. ``scorer="auto"`` uses ``make_scorer()``;
    ``None`` skips scoring.
    """
    columns = ["ticker", "sentiment", "n_headlines", "n_relevant", "news_summary"]
    init_sentiment_db(db_path)
    run_date = run_date or datetime.now(timezone.utc).date().isoformat()
    as_of = as_of or {}
    if scorer == "auto":
        scorer = make_scorer()
    rows = []

    for ticker in tickers:
        row = {"ticker": ticker, "sentiment": float("nan"), "n_headlines": 0, "n_relevant": 0, "news_summary": ""}
        rows.append(row)
        if scorer is None:
            continue
        items = fetch_headlines(ticker)
        row["n_headlines"] = len(items)
        if not items:
            continue

        try:
            scored, summary = _score_ticker(scorer, ticker, items, db_path)
        except ScorerUnavailable as e:
            print(f"  [sentiment] {e} — skipping sentiment for this run")
            scorer = None
            continue
        except Exception as e:  # one ticker failing must not stop the others
            print(f"  [{ticker}] sentiment failed — {e.__class__.__name__}: {e}")
            continue

        score, n_rel = aggregate(scored)
        row.update(sentiment=score, n_relevant=n_rel, news_summary=summary)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO sentiment_log
                   (date, ticker, as_of, sentiment, n_headlines, n_relevant, summary, model)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_date, ticker, as_of.get(ticker), None if math.isnan(score) else score,
                 len(items), n_rel, summary, scorer.name),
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
    parser = argparse.ArgumentParser(description="News sentiment (FinBERT by default)")
    parser.add_argument("--tickers", nargs="+", help="Score these tickers now and print the result")
    parser.add_argument("--evaluate", action="store_true", help="Test logged sentiment against forward returns")
    parser.add_argument("--backend", choices=["finbert", "claude", "off"], help="Override SENTIMENT_BACKEND")
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.db)
    elif args.tickers:
        out = get_sentiment(args.tickers, db_path=args.db, scorer=make_scorer(args.backend))
        with pd.option_context("display.max_colwidth", 120, "display.width", 220):
            print(out.to_string(index=False))
    else:
        parser.print_help()
