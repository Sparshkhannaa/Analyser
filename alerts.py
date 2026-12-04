import os

import requests
from dotenv import load_dotenv

load_dotenv()


def send_telegram(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return False
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
        timeout=10,
    )
    return resp.ok


def format_daily_message(
    scan_df,
    opened: list[dict],
    closed: list[dict],
    still_open: list[dict],
    today: str,
    queued: "list[dict] | None" = None,
) -> str:
    lines = [f"*Scanner — {today}*\n"]

    import pandas as pd
    new_longs = scan_df[scan_df["signal"] == 1] if (scan_df is not None and not scan_df.empty) else pd.DataFrame()

    if not new_longs.empty:
        lines.append("*Signals Today*")
        for _, row in new_longs.iterrows():
            flag = "✅" if row["regime_ok"] else "❌"
            earn = "  ⚠️ earnings" if row["near_earnings"] else ""
            lines.append(f"`{row['ticker']:<6}` {row['prob']:.2f}  {flag}{earn}{_news_tag(row)}")
    else:
        lines.append("_No signals today_")

    notable = _notable_news(scan_df)
    if notable:
        lines.append("\n*Notable news* _(logged only, not used for trades)_")
        lines.extend(notable)

    if queued:
        lines.append("\n*Queued — buy at next open*")
        for p in queued:
            stop = f"  stop -{p['stop_pct'] * 100:.1f}%" if p.get("stop_pct") else ""
            lines.append(f"`{p['ticker']}` (prob {p['prob']:.2f}){stop}")

    if opened:
        lines.append("\n*Filled*")
        for p in opened:
            when = f" on {p['open_date']}" if p.get("open_date") else ""
            lines.append(f"`{p['ticker']}` @ ${p['entry_price']:.2f}{when}  (prob {p['prob']:.2f})")

    if still_open:
        lines.append("\n*Holding*")
        for p in still_open:
            stop_pct = p.get("stop_pct") or 0.02
            stop = p["entry_price"] * (1 - stop_pct)
            lines.append(
                f"`{p['ticker']}` entry ${p['entry_price']:.2f}  stop ${stop:.2f}  since {p['open_date']}"
            )

    if closed:
        lines.append("\n*Closed*")
        for p in closed:
            sign = "+" if p["pnl_pct"] >= 0 else ""
            lines.append(
                f"`{p['ticker']}` {sign}{p['pnl_pct']:.1f}%  [{p['exit_reason']}]"
                + (f"  {p['exit_date']}" if p.get("exit_date") else "")
            )

    return "\n".join(lines)


NOTABLE_SENTIMENT = 0.5


def _md_escape(text: str) -> str:
    """Escape Telegram legacy-Markdown control characters in free text."""
    for ch in ("\\", "_", "*", "`", "["):
        text = text.replace(ch, "\\" + ch)
    return text


def _has_sentiment(row) -> bool:
    try:
        return row.get("sentiment") is not None and row["sentiment"] == row["sentiment"]  # not NaN
    except (KeyError, TypeError):
        return False


def _news_tag(row) -> str:
    return f"  news {row['sentiment']:+.1f}" if _has_sentiment(row) else ""


def _notable_news(scan_df) -> list[str]:
    if scan_df is None or scan_df.empty or "sentiment" not in scan_df.columns:
        return []
    out = []
    strong = scan_df[scan_df["sentiment"].abs() >= NOTABLE_SENTIMENT]
    for _, row in strong.sort_values("sentiment").iterrows():
        summary = str(row.get("news_summary") or "").strip()
        line = f"`{row['ticker']}` {row['sentiment']:+.1f}"
        if summary:
            line += f" — {_md_escape(summary[:160])}"
        out.append(line)
    return out
