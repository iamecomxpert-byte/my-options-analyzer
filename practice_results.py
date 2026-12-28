"""Fills in what each BUY would have made if you had followed it exactly.

Uses daily prices and writes only to the Practice_ columns of the
Saturday_Signals tab, never to the columns where you type your own trades.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import yfinance as yf

import trade_log
from trade_log import _column_letter, _get_cell, _write_cells, to_date, to_number

BENCHMARK = "SPY"  # a fund that follows the S&P 500
WAITING, OPEN, REPEAT, NO_ENTRY = "Waiting", "Open", "Repeat signal", "No entry"
FINISHED = ("Target hit", "Stop hit", "Time limit", REPEAT, NO_ENTRY)
SCORECARD_ROW = 8


def load_prices(ticker, first_day):
    """Daily bars for finished trading days, as a list of dicts, oldest first."""
    hist = yf.Ticker(ticker).history(start=first_day.isoformat(), auto_adjust=False)
    if hist is None or hist.empty:
        return []
    now = datetime.now(ZoneInfo("America/New_York"))
    # Today's bar is still changing until the US market has closed
    last_day = now.date() if now.hour >= 17 else now.date() - timedelta(days=1)
    return [
        {
            "date": stamp.date(), "open": float(bar["Open"]), "high": float(bar["High"]),
            "low": float(bar["Low"]), "close": float(bar["Close"]),
            "split": float(bar.get("Stock Splits", 0) or 0),
        }
        for stamp, bar in hist.dropna(subset=["Open", "High", "Low", "Close"]).iterrows()
        if stamp.date() <= last_day
    ]


def follow_trade(bars, signal_day, stop, target, max_days):
    """Follow one BUY from the next day's opening price to its exit.

    Returns a dict with "result" and, once known, entry_date, entry, exit_date, exit.
    """
    # Yahoo restates old prices after a share split, so restate the saved levels too
    for bar in bars:
        if bar["date"] > signal_day and bar["split"] > 0:
            stop, target = stop / bar["split"], target / bar["split"]

    held = [bar for bar in bars if bar["date"] > signal_day]
    if not held:
        return {"result": WAITING}
    entry = held[0]["open"]
    if not stop < entry < target:
        return {"result": NO_ENTRY}
    trade = {"result": OPEN, "entry_date": held[0]["date"], "entry": entry}

    for day, bar in enumerate(held, start=1):
        if bar["open"] <= stop:
            result, price = "Stop hit", bar["open"]  # opened below the stop
        elif bar["open"] >= target:
            result, price = "Target hit", bar["open"]
        elif bar["low"] <= stop:  # if both were touched, assume the stop came first
            result, price = "Stop hit", stop
        elif bar["high"] >= target:
            result, price = "Target hit", target
        elif max_days and day >= max_days:
            result, price = "Time limit", bar["close"]
        else:
            continue
        return {**trade, "result": result, "exit_date": bar["date"], "exit": price}
    return trade


def benchmark_change(bars, first_day, last_day):
    """S&P 500 fund's change from the opening on first_day to the close on last_day."""
    start = next((b["open"] for b in bars if b["date"] == first_day), None)
    end = next((b["close"] for b in bars if b["date"] == last_day), None)
    return end / start - 1 if start and end else None


def update_practice_results(spreadsheet):
    """Update every unfinished BUY. Returns the tickers whose prices were missing."""
    ws, col = trade_log.open_signals_tab(spreadsheet)
    _add_practice_scorecard(spreadsheet, col)
    rows = ws.get_all_values(value_render_option="FORMULA")

    by_ticker, cells = {}, []
    for number, row in enumerate(rows[1:], start=2):
        cell = {name: _get_cell(row, index) for name, index in col.items()}
        signal_day = to_date(cell["Run_Date"])
        stop, target = to_number(cell["Stop_Loss"]), to_number(cell["Target_Price"])
        if (
            str(cell["Signal"]).split("|")[0].strip() == "BUY" and cell["Entry_Status"] == "BUY NOW"
            and signal_day and stop and target
        ):
            by_ticker.setdefault(str(cell["Ticker"]).strip().upper(), []).append(
                {"row": number, "cell": cell, "day": signal_day, "stop": stop, "target": target}
            )
        elif cell["Practice_Result"] == WAITING:
            cells.append((number, col["Practice_Result"], ""))  # a same-day re-run withdrew the BUY

    pending_days = [
        s["day"] for signals in by_ticker.values() for s in signals
        if s["cell"]["Practice_Result"] not in FINISHED
    ]
    if not pending_days:
        _write_cells(ws, cells)
        return []
    # Start a little early, so no prices at all always means a download problem
    margin = timedelta(days=10)
    benchmark = load_prices(BENCHMARK, min(pending_days) - margin)

    no_prices = []
    for ticker, signals in by_ticker.items():
        signals.sort(key=lambda s: (s["day"], s["row"]))
        pending = [s for s in signals if s["cell"]["Practice_Result"] not in FINISHED]
        if not pending:
            continue
        bars = load_prices(ticker, pending[0]["day"] - margin)
        if not bars:
            no_prices.append(ticker)
            continue
        busy_until = None  # last day of the previous trade in this stock
        for signal in signals:
            cell = signal["cell"]
            if cell["Practice_Result"] in FINISHED:
                busy_until = to_date(cell["Practice_Exit_Date"]) or busy_until
                continue
            if busy_until and signal["day"] < busy_until:
                trade = {"result": REPEAT}
            else:
                trade = follow_trade(
                    bars, signal["day"], signal["stop"], signal["target"], to_number(cell["Max_Hold_Days"])
                )
            if trade["result"] in (OPEN, WAITING):
                busy_until = datetime.max.date()
            change = versus = ""
            if "exit" in trade:
                busy_until = trade["exit_date"]
                change = trade["exit"] / trade["entry"] - 1
                versus = benchmark_change(benchmark, trade["entry_date"], trade["exit_date"])
                if versus is None:
                    continue  # finish it on a later run, once the S&P 500 price is there
            new = {
                "Practice_Entry_Date": trade["entry_date"].isoformat() if "entry_date" in trade else "",
                "Practice_Entry": round(trade["entry"], 2) if "entry" in trade else "",
                "Practice_Exit_Date": trade["exit_date"].isoformat() if "exit_date" in trade else "",
                "Practice_Exit": round(trade["exit"], 2) if "exit" in trade else "",
                "Practice_Pct": round(change, 5) if change != "" else "",
                "Practice_SPY_Pct": round(versus, 5) if versus != "" else "",
                "Practice_Result": trade["result"],
            }
            if trade["result"] != cell["Practice_Result"]:
                cells += [(signal["row"], col[name], value) for name, value in new.items()]
    _write_cells(ws, cells)
    return no_prices


def _add_practice_scorecard(spreadsheet, col):
    """Add the practice table under the existing Scorecard table, once."""
    ws = spreadsheet.worksheet(trade_log.SCORECARD_TAB)
    if any(str(v).strip() for row in ws.get_all_values()[SCORECARD_ROW - 1:] for v in row):
        return

    def column(name):
        letter = _column_letter(col[name])
        return f"{trade_log.SIGNALS_TAB}!${letter}$2:${letter}"

    setup, result = column("Setup_Type"), column("Practice_Result")
    change, versus = column("Practice_Pct"), column("Practice_SPY_Pct")
    rows = [[
        "If you had followed every BUY", "Finished", "Open", "Won", "Win rate",
        "Average result", "S&P 500, same days", "Difference",
    ]]
    for label, kind in (("Trend BUY", "TREND"), ("Dip BUY", "DIP"), ("All", "?*")):
        n = SCORECARD_ROW + len(rows)
        rows.append([
            label,
            f'=COUNTIFS({setup},"{kind}",{change},">-1")',
            f'=COUNTIFS({setup},"{kind}",{result},"{OPEN}")',
            f'=COUNTIFS({setup},"{kind}",{change},">0")',
            f'=IF(B{n}=0,"",D{n}/B{n})',
            f'=IF(B{n}=0,"",AVERAGEIFS({change},{setup},"{kind}",{change},">-1"))',
            f'=IF(B{n}=0,"",AVERAGEIFS({versus},{setup},"{kind}",{change},">-1"))',
            f'=IF(B{n}=0,"",F{n}-G{n})',
        ])
    rows.append(["Before trading costs and dividends. Judge it after at least 50 finished trades."])
    _write_cells(ws, [(SCORECARD_ROW + r, c, v) for r, row in enumerate(rows) for c, v in enumerate(row)])
    first, last = SCORECARD_ROW + 1, SCORECARD_ROW + 3
    ws.format(f"E{first}:E{last}", {"numberFormat": {"type": "PERCENT", "pattern": "0%"}})
    ws.format(f"F{first}:H{last}", {"numberFormat": {"type": "PERCENT", "pattern": "0.0%"}})
