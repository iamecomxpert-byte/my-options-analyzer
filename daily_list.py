"""The "My stocks today" list on the Dashboard: one decision per stock, closest to a BUY first.

Every decision comes from analysis_engine.evaluate_ticker, the same one the emails use.
Nothing here changes a decision, and nothing here writes to the sheet.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import yfinance as yf

from analysis_engine import BUY_WIN_RATE, evaluate_ticker, fetch_market_context, select_daily_list
from strategy_summary import plain
from trade_log import is_option, to_date, to_number

# Used when the Watchlist sheet is not connected
DEFAULT_TICKERS = (
    "AAPL NVDA NBIS CRWV SNDK TSM BKNG PLTR KTOS MSFT GLW SHOP HOOD INTC AVGO "
    "LLY UNH JNJ ABT AMGN MRK JPM V MA GS PGR BRK-B WMT COST PG "
    "KO PEP CAT GE HON WM EMR XOM CVX COP NEE SO DUK ECL SHW "
    "GOOGL META NFLX DIS AMZN HD LOW MCD AMD TXN QCOM CRM ORCL"
).split()
MAX_TYPED = 100  # a limit for typed text only; the Watchlist sheet is always checked in full
MAX_REASONS = 2
SETUP_NAMES = {"TREND": "Trend", "DIP": "Dip"}


def clean_tickers(text: str) -> list[str]:
    """Turn typed text into a list of tickers without repeats."""
    found = re.findall(r"[A-Z0-9][A-Z0-9.\-^=]*", str(text).upper())
    return list(dict.fromkeys(found))


def _records(values: list[list[str]]):
    """Yield a cell(name) lookup for each row, using column names so extra columns don't matter."""
    col = {str(h).strip(): i for i, h in enumerate(values[0])} if values else {}
    for row in values[1:]:
        yield lambda name, row=row: str(row[col[name]]).strip() if name in col and col[name] < len(row) else ""


def parse_watchlist(values: list[list[str]]) -> list[dict]:
    """Active stocks in the Watchlist tab, chosen the same way as the daily tracker."""
    stocks = {}
    for cell in _records(values):
        ticker = cell("Ticker").upper()
        if ticker and cell("Active (Yes/No)").upper() in ("YES", "Y", "TRUE", "1"):
            stocks.setdefault(ticker, {
                "ticker": ticker,
                "owned": cell("Status").upper() == "ENTERED",
                "stop": to_number(cell("Active_Stop")),
                "target": to_number(cell("Active_Target")),
            })
    return list(stocks.values())


def parse_week_usage(values: list[list[str]], today: date) -> tuple[float, int, set]:
    """Dollars and stock trades since Monday, and stocks with an open trade. Options don't count.

    This gives the same answer as trade_log.week_usage, which can add columns to the sheet.
    The dashboard must never change the sheet, so it works from rows that were only read.
    """
    monday = today - timedelta(days=today.weekday())
    dollars, trades, open_tickers = 0.0, 0, set()
    for cell in _records(values):
        if cell("Traded").upper() != "YES" or is_option(cell("Instrument")):
            continue
        if not cell("Exit_Date") and not cell("Exit_Price"):
            open_tickers.add(cell("Ticker").upper())
        entered = to_date(cell("Entry_Date"))
        if entered and entered >= monday:
            trades += 1
            dollars += to_number(cell("Invested_USD")) or 0.0
    return dollars, trades, open_tickers


def evaluate_list(stocks: list[dict], cfg) -> list[dict]:
    """Get today's decision for each stock. "rec" is None when a stock can't be checked."""
    spy_returns, vix = fetch_market_context()

    def check(stock):
        result = None
        for attempt in range(2):  # Yahoo sometimes refuses a request, so try once more
            if attempt:
                time.sleep(1)
            try:
                result = evaluate_ticker(stock["ticker"], cfg, spy_returns, vix)
            except Exception:
                pass
            if result:
                break
        return {**stock, **(result or {"payload": None, "rec": None})}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(check, stocks))


def fetch_industries(tickers: list[str]) -> dict:
    """Yahoo's industry for each ticker. None when it can't be found, for example for a fund."""
    def find(ticker):
        for attempt in range(2):
            if attempt:
                time.sleep(1)
            try:
                quotes = yf.Search(ticker, max_results=5, news_count=0).quotes
                return next((q.get("industry") for q in quotes if q.get("symbol") == ticker), None)
            except Exception:
                pass
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(tickers, pool.map(find, tickers)))


def buy_tickers(rows: list[dict]) -> list[str]:
    return [r["ticker"] for r in rows if r["rank"] in (1, 2, 3)]


def industry_warnings(rows: list[dict], industries: dict) -> list[str]:
    """Point out BUYs in the same industry. This never changes the order or a decision."""
    buys, groups = buy_tickers(rows), {}
    for ticker in buys:
        if industries.get(ticker):
            groups.setdefault(industries[ticker], []).append(ticker)
    warnings = [
        f"{', '.join(names[:-1])} and {names[-1]} are in the same industry ({industry.replace('—', ', ')}), "
        "so they tend to rise and fall together. Consider taking only one."
        for industry, names in groups.items() if len(names) > 1
    ]
    unknown = [t for t in buys if not industries.get(t)]
    if unknown and len(buys) > 1:
        warnings.append(f"No industry was found for {', '.join(unknown)}, so compare {'it' if len(unknown) == 1 else 'them'} with the other BUYs yourself.")
    return warnings


def holding_back(rec: dict) -> str:
    """What a stock is missing to be a BUY, in plain words."""
    if rec.get("missing"):
        return "Missing: " + "; ".join(rec["missing"])
    if rec["signal_bucket"] == "ALMOST":
        return rec["gate_reason"]
    against = [re.sub(r"^[^\w\d]+", "", str(d)) for d in rec.get("factor_details", []) if str(d).startswith(("❌", "⚠️"))]
    if against:
        return "Score too low. Main points against: " + "; ".join(against[:MAX_REASONS])
    return "Score too low: not enough points in its favour"


def _owned_row(item: dict) -> dict:
    price = item["payload"]["price"] if item["payload"] else None
    stop, target = item.get("stop"), item.get("target")
    if price is None:
        label, note = "⚠️ YOU OWN THIS: NO PRICE", "The price could not be loaded. Check it with your broker."
    elif stop is not None and price <= stop:
        label, note = "🚨 YOU OWN THIS: STOP HIT", f"${price:.2f} is at or below your stop of ${stop:.2f}."
    elif target is not None and price >= target:
        label, note = "🎯 YOU OWN THIS: TARGET HIT", f"${price:.2f} is at or above your target of ${target:.2f}."
    elif stop is None or target is None:
        label, note = "⚠️ YOU OWN THIS: NO ALARM", "The stop or target is missing from your Watchlist sheet, so it can't be checked."
    else:
        label, note = "🔵 YOU OWN THIS: HOLD", f"Your stop is ${stop:.2f} and your target is ${target:.2f}."
    return {"rank": 0, "label": label, "note": note, "price": price}


def build_rows(evaluations: list[dict], cfg, spent: float = 0.0, trades: int = 0, open_tickers=()) -> list[dict]:
    """One row per stock: owned first, then BUYs, almost ready, wait, avoid and no data."""
    new_ideas = [e for e in evaluations if not e.get("owned") and e["rec"] and e["ticker"] not in open_tickers]
    shortlist, also_qualified, practice = select_daily_list(new_ideas, cfg, spent, trades)
    group = {id(e): name for name, items in
             (("buy", shortlist), ("also", also_qualified), ("practice", practice)) for e in items}

    # BUYs keep the engine's own order. The rest go by fewest missing conditions, then score.
    buy_order = {id(e): i for i, e in enumerate(shortlist + practice + also_qualified)}

    rows = []
    for item in evaluations:
        rec, score = item["rec"], None
        if item.get("owned"):
            row = _owned_row(item)
        elif rec is None:
            row = {"rank": 7, "label": "⚪ NO DATA", "note": "This stock could not be checked. Try again later.", "price": None}
        else:
            score, bucket = rec["net_score"], rec["signal_bucket"]
            row = {"price": item["payload"]["price"]}
            if bucket == "BUY":
                now = rec["entry_status"] == "BUY NOW"
                setup = SETUP_NAMES.get(rec["setup_type"], "")
                kind = group.get(id(item), "open")
                when = "price is in the buy zone" if now else "wait for the buy zone"
                row["note"] = (
                    f"{when[0].upper()}{when[1:]}: ${rec['entry_zone_low']:.2f} to ${rec['entry_zone_high']:.2f}. "
                    f"Stop ${rec['stop_loss']:.2f}, target ${rec['target_price']:.2f}."
                )
                if rec["alloc_usd"] and row["price"]:
                    # On the full amount for one trade, also for a BUY that is over this week's limit
                    row["loss"] = rec["alloc_usd"] * (row["price"] - rec["stop_loss"]) / row["price"]
                    row["loss_on"] = rec["alloc_usd"]
                if rec.get("max_hold_days"):
                    row["note"] += f" Close after {rec['max_hold_days']} trading days if neither is hit."
                if rec.get("earnings_days_until") is None:
                    row["note"] += " ⚠️ No earnings date was found, so check it before buying."
                if kind == "open":
                    row.update(rank=3, label="🔵 STILL A BUY, but you already have a trade in it")
                elif kind == "practice":
                    row.update(rank=2, label=f"🔵 PRACTICE {setup} BUY ($0)")
                elif kind == "also":
                    row.update(rank=3, label=f"🟢 {setup} BUY, over your weekly limit ($0)")
                else:
                    row.update(rank=1, label=f"🟢 {setup} BUY {'NOW' if now else 'AT PRICE'}, up to ${item['alloc_usd']:.0f}")
            else:
                rank, label = {"ALMOST": (4, "🟡 ALMOST READY"), "SELL": (6, "🔴 AVOID")}.get(bucket, (5, "🟡 WAIT"))
                row.update(rank=rank, label=label, note=holding_back(rec))
            if not rec.get("options_loaded", True):
                row["note"] += " (Option prices didn't load, so the score is incomplete.)"
        row.update(
            ticker=item["ticker"], score=score,
            score_text="" if score is None else f"{score:+.1f}",
            order=buy_order.get(id(item), len((rec or {}).get("missing") or [])),
        )
        rows.append(row)
    rows.sort(key=lambda r: (r["rank"], r["order"], -(r["score"] if r["score"] is not None else 0), r["ticker"]))
    return rows


def headline(rows: list[dict]) -> str:
    """One sentence that says what today's list means."""
    count = lambda *ranks: sum(r["rank"] in ranks for r in rows)
    urgent = sum("HIT" in r["label"] for r in rows)
    parts = []
    if urgent:
        parts.append(f"{urgent} stock{'s' if urgent != 1 else ''} you own hit a stop or target")
    parts.append(f"{count(1)} to buy with money")
    parts.append(f"{count(2)} practice BUY{'s' if count(2) != 1 else ''}")
    parts.append(f"{count(4)} almost ready")
    parts.append(f"{count(3, 5, 6)} to leave for now")
    if count(7):
        parts.append(f"{count(7)} could not be checked")
    return ", ".join(parts) + "."


def caution(rows: list[dict]) -> str:
    """What is and isn't proven about today's BUYs."""
    text = "No BUY rule in this app has been shown to beat simply holding the S&P 500."
    if any(r["rank"] in (1, 3) for r in rows):
        text += f" In past-price tests the BUY rule won about {BUY_WIN_RATE}% of trades, so expect about {100 - BUY_WIN_RATE} in 100 to lose money."
    if any(r["rank"] == 2 for r in rows):
        text += " Practice BUYs are for tracking only."
    return text


def as_table(rows: list[dict]) -> str:
    """A Markdown table for Streamlit."""
    def safe(text):
        return plain(text).replace("|", "/").replace("$", "\\$")

    def tone(row):
        """Color only what needs attention: money BUYs, and a stock to avoid or sell."""
        color = "red" if "STOP HIT" in row["label"] or row["rank"] == 6 else "green" if row["rank"] == 1 or "TARGET HIT" in row["label"] else None
        return f":{color}[**{safe(row['label'])}**]" if color else safe(row["label"])

    lines = ["| Stock | Price | Decision | Loss at stop | Score | Why, or what to do |", "|---|---|---|---|---|---|"]
    for r in rows:
        price = f"${r['price']:.2f}" if r["price"] is not None else "–"
        loss = f"${r['loss']:.0f} on ${r['loss_on']:.0f}" if r.get("loss") else ""
        lines.append(f"| **{safe(r['ticker'])}** | {safe(price)} | {tone(r)} | {safe(loss)} | {r['score_text']} | {safe(r['note'])} |")
    return "\n".join(lines)
