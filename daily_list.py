"""The "My stocks today" list on the Dashboard: one decision per stock, closest to a BUY first.

Every decision comes from analysis_engine.evaluate_ticker, the same one the emails use.
Nothing here changes a decision, and nothing here writes to the sheet.
"""
import re
from concurrent.futures import ThreadPoolExecutor

from analysis_engine import evaluate_ticker, fetch_market_context, select_daily_list

DEFAULT_TICKERS = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "PLTR"]
MAX_TICKERS = 40
MAX_REASONS = 2
SETUP_NAMES = {"TREND": "Trend", "DIP": "Dip"}


def clean_tickers(text: str) -> list[str]:
    """Turn typed text into a list of tickers without repeats."""
    found = re.findall(r"[A-Z0-9][A-Z0-9.\-^=]*", str(text).upper())
    return list(dict.fromkeys(found))[:MAX_TICKERS]


def _number(value):
    try:
        return float(str(value).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def parse_watchlist(values: list[list[str]]) -> list[dict]:
    """Active stocks in the Watchlist tab, chosen the same way as the daily tracker."""
    if not values:
        return []
    col = {str(h).strip(): i for i, h in enumerate(values[0])}

    def cell(row, name):
        i = col.get(name)
        return str(row[i]).strip() if i is not None and i < len(row) else ""

    stocks = {}
    for row in values[1:]:
        ticker = cell(row, "Ticker").upper()
        if ticker and cell(row, "Active (Yes/No)").upper() in ("YES", "Y", "TRUE", "1"):
            stocks.setdefault(ticker, {
                "ticker": ticker,
                "owned": cell(row, "Status").upper() == "ENTERED",
                "stop": _number(cell(row, "Active_Stop")),
                "target": _number(cell(row, "Active_Target")),
            })
    return list(stocks.values())[:MAX_TICKERS]


def evaluate_list(stocks: list[dict], cfg) -> list[dict]:
    """Get today's decision for each stock. "rec" is None when a stock can't be checked."""
    spy_returns, vix = fetch_market_context()

    def check(stock):
        try:
            result = evaluate_ticker(stock["ticker"], cfg, spy_returns, vix)
        except Exception:
            result = None
        return {**stock, **(result or {"payload": None, "rec": None})}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(check, stocks))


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


def build_rows(evaluations: list[dict], cfg) -> list[dict]:
    """One row per stock: owned first, then BUYs, almost ready, wait, avoid and no data."""
    new_ideas = [e for e in evaluations if not e.get("owned") and e["rec"]]
    shortlist, also_qualified, practice = select_daily_list(new_ideas, cfg)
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
                kind = group[id(item)]
                when = "price is in the buy zone" if now else "wait for the buy zone"
                row["note"] = (
                    f"{when[0].upper()}{when[1:]}: ${rec['entry_zone_low']:.2f} to ${rec['entry_zone_high']:.2f}. "
                    f"Stop ${rec['stop_loss']:.2f}, target ${rec['target_price']:.2f}."
                )
                if rec.get("max_hold_days"):
                    row["note"] += f" Close after {rec['max_hold_days']} trading days if neither is hit."
                if kind == "practice":
                    row.update(rank=2, label=f"🔵 PRACTICE {setup} BUY ($0)")
                elif kind == "also":
                    row.update(rank=3, label=f"🟢 {setup} BUY, over budget ($0)")
                else:
                    row.update(rank=1, label=f"🟢 {setup} BUY {'NOW' if now else 'AT PRICE'}, up to ${item['alloc_usd']:.0f}")
            else:
                rank, label = {"ALMOST": (4, "🟡 ALMOST READY"), "SELL": (6, "🔴 AVOID")}.get(bucket, (5, "🟡 WAIT"))
                row.update(rank=rank, label=label, note=holding_back(rec))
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
        text += " In past-price tests the BUY rule won about 56% of trades, so expect more than 4 in 10 to lose money."
    if any(r["rank"] == 2 for r in rows):
        text += " Practice BUYs are for tracking only."
    return text


def as_table(rows: list[dict]) -> str:
    """A Markdown table for Streamlit."""
    def safe(text):
        return str(text).replace("|", "/").replace("$", "\\$")

    lines = ["| Stock | Price | Decision | Score | Why, or what to do |", "|---|---|---|---|---|"]
    for r in rows:
        price = f"${r['price']:.2f}" if r["price"] is not None else "–"
        lines.append(f"| **{safe(r['ticker'])}** | {safe(price)} | {safe(r['label'])} | {r['score_text']} | {safe(r['note'])} |")
    return "\n".join(lines)
