"""Records signals, trades and outcomes in the Saturday_Signals tab.

The scripts fill in the signal columns, you fill in the trade columns, and
Google Sheets works out the result columns with ordinary formulas. The scripts
never write to the trade columns.
"""
from datetime import date, datetime, timedelta

import gspread
from gspread.utils import rowcol_to_a1

SIGNALS_TAB = "Saturday_Signals"
SCORECARD_TAB = "Scorecard"

# Filled in by the scripts
SIGNAL_COLUMNS = [
    "Run_Date", "Ticker", "Signal", "Alloc_USD", "Spot", "Entry_Low", "Entry_High",
    "Stop_Loss", "Target_Price", "Gate_Status", "Reason", "Setup_Type", "Source",
    "Entry_Status", "Max_Hold_Days",
    # Kept only to learn later which indicators help. They don't decide a BUY.
    "Score", "RSI", "Bollinger", "ATR_Pct", "Dist_200_Pct", "VIX", "Beta",
    "IV_HV", "Put_Call", "Skew", "Verdict",
]
# Filled in by you
TRADE_COLUMNS = [
    "Traded", "Instrument", "Entry_Date", "Entry_Price", "Quantity",
    "Exit_Date", "Exit_Price", "Exit_Reason", "Option_Expiry",
    "My_Stop", "My_Target",  # only needed when they differ from Stop_Loss and Target_Price
]
# Worked out by the sheet
RESULT_COLUMNS = ["Invested_USD", "PnL_USD", "PnL_Pct", "Result"]
# Filled in by practice_results.py: the result if you had followed the BUY exactly
PRACTICE_COLUMNS = [
    "Practice_Entry_Date", "Practice_Entry", "Practice_Exit_Date", "Practice_Exit",
    "Practice_Pct", "Practice_SPY_Pct", "Practice_Result",
]
ALL_COLUMNS = SIGNAL_COLUMNS + TRADE_COLUMNS + RESULT_COLUMNS + PRACTICE_COLUMNS

DROPDOWNS = {
    "Traded": ["Yes", "No"],
    "Instrument": ["Stock", "Call option"],
    "Exit_Reason": ["Target hit", "Stop hit", "Other"],
}


def to_date(value):
    """Turn a sheet date (serial number or typed text) into a date, else None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return date(1899, 12, 30) + timedelta(days=int(value))
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(value).strip(), fmt).date()
        except ValueError:
            pass
    return None


def to_number(value):
    try:
        return float(str(value).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def _column_letter(index):
    return rowcol_to_a1(1, index + 1)[:-1]


def _result_formulas(col, row):
    ref = {name: f"{_column_letter(col[name])}{row}" for name in TRADE_COLUMNS + RESULT_COLUMNS}
    # One option contract covers 100 shares
    size = f'{ref["Quantity"]}*IF({ref["Instrument"]}="Call option",100,1)'
    entry, exit_ = ref["Entry_Price"], ref["Exit_Price"]
    invested, pnl = ref["Invested_USD"], ref["PnL_USD"]
    return {
        "Invested_USD": f'=IF(OR({entry}="",{ref["Quantity"]}=""),"",{entry}*{size})',
        "PnL_USD": f'=IF(OR({invested}="",{exit_}=""),"",({exit_}-{entry})*{size})',
        "PnL_Pct": f'=IF({pnl}="","",{pnl}/{invested})',
        "Result": (
            f'=IF({ref["Traded"]}<>"Yes","",IF({pnl}="","Open",'
            f'IF({pnl}>0,"Success",IF({pnl}<0,"Failed","Break-even"))))'
        ),
    }


def _get_cell(row, index):
    return row[index] if index < len(row) else ""


def _plain(value):
    """Convert numpy numbers to ordinary ones so they can be sent to Google."""
    return value.item() if hasattr(value, "item") else value


def _write_cells(ws, cells):
    """cells is a list of (row, column index, value)."""
    if cells:
        ws.batch_update(
            [{"range": rowcol_to_a1(r, c + 1), "values": [[_plain(v)]]} for r, c, v in cells],
            value_input_option="USER_ENTERED",
        )


def open_signals_tab(spreadsheet):
    """Open the tab, adding any missing columns to the right of existing ones."""
    try:
        ws = spreadsheet.worksheet(SIGNALS_TAB)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=SIGNALS_TAB, rows=200, cols=len(ALL_COLUMNS) + 2)

    headers = [str(h).strip() for h in ws.row_values(1)]
    missing = [name for name in ALL_COLUMNS if name not in headers]
    if missing:
        first_new = len(headers)
        needed = first_new + len(missing)
        if ws.col_count < needed:
            ws.add_cols(needed - ws.col_count)
        _write_cells(ws, [(1, first_new + i, name) for i, name in enumerate(missing)])
        headers += missing
        _format_columns(spreadsheet, ws, headers, missing)
    col = {name: headers.index(name) for name in ALL_COLUMNS}
    _add_scorecard(spreadsheet, col)
    return ws, col


def _format_columns(spreadsheet, ws, headers, names):
    requests = []
    for name in names:
        index = headers.index(name)
        cells = {
            "sheetId": ws.id, "startRowIndex": 1,
            "startColumnIndex": index, "endColumnIndex": index + 1,
        }
        if name in DROPDOWNS:
            requests.append({"setDataValidation": {"range": cells, "rule": {
                "condition": {
                    "type": "ONE_OF_LIST",
                    "values": [{"userEnteredValue": v} for v in DROPDOWNS[name]],
                },
                "showCustomUi": True, "strict": True,
            }}})
        elif name in ("Entry_Date", "Exit_Date", "Option_Expiry"):
            requests.append({"setDataValidation": {"range": cells, "rule": {
                "condition": {"type": "DATE_IS_VALID"}, "strict": True,
            }}})
        number_format = {
            "PnL_Pct": {"type": "PERCENT", "pattern": "0.0%"},
            "Practice_Pct": {"type": "PERCENT", "pattern": "0.0%"},
            "Practice_SPY_Pct": {"type": "PERCENT", "pattern": "0.0%"},
            "Practice_Entry_Date": {"type": "DATE", "pattern": "yyyy-mm-dd"},
            "Practice_Exit_Date": {"type": "DATE", "pattern": "yyyy-mm-dd"},
            "Entry_Date": {"type": "DATE", "pattern": "yyyy-mm-dd"},
            "Exit_Date": {"type": "DATE", "pattern": "yyyy-mm-dd"},
            "Option_Expiry": {"type": "DATE", "pattern": "yyyy-mm-dd"},
        }.get(name)
        if number_format:
            requests.append({"repeatCell": {
                "range": cells,
                "cell": {"userEnteredFormat": {"numberFormat": number_format}},
                "fields": "userEnteredFormat.numberFormat",
            }})
    if requests:
        spreadsheet.batch_update({"requests": requests})


def _add_scorecard(spreadsheet, col):
    """Create the Scorecard tab once. It updates itself through formulas."""
    try:
        spreadsheet.worksheet(SCORECARD_TAB)
        return
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=SCORECARD_TAB, rows=20, cols=10)

    def column(name):
        letter = _column_letter(col[name])
        return f"{SIGNALS_TAB}!${letter}$2:${letter}"

    setup, result, pnl = column("Setup_Type"), column("Result"), column("PnL_USD")
    rows = [["Setup", "Trades", "Open", "Success", "Failed", "Break-even", "Win rate", "Total profit USD"]]
    outcomes = ("Open", "Success", "Failed", "Break-even")

    def win_rate(n):
        return f'=IF(SUM(D{n}:F{n})=0,"",D{n}/SUM(D{n}:F{n}))'

    for n, label, kind in ((2, "Trend BUY", "TREND"), (3, "Dip BUY", "DIP")):
        rows.append([
            label, f"=SUM(C{n}:F{n})",
            *[f'=COUNTIFS({setup},"{kind}",{result},"{outcome}")' for outcome in outcomes],
            win_rate(n), f'=SUMIFS({pnl},{setup},"{kind}",{result},"?*")',
        ])
    # Whatever is left over once Trend and Dip are taken off the total
    rows.append([
        "No setup recorded", *[f"={c}5-{c}2-{c}3" for c in "BCDEF"], win_rate(4), "=H5-H2-H3",
    ])
    rows.append([
        "All trades", "=SUM(C5:F5)", *[f'=COUNTIF({result},"{outcome}")' for outcome in outcomes],
        win_rate(5), f'=SUMIFS({pnl},{result},"?*")',
    ])
    _write_cells(ws, [(r, c, v) for r, row in enumerate(rows, 1) for c, v in enumerate(row)])
    ws.format("G2:G5", {"numberFormat": {"type": "PERCENT", "pattern": "0%"}})


def record_signals(spreadsheet, signals, source):
    """Add signals, or refresh the same day's row when a job is run again.

    A ticker whose row already holds anything you typed is left alone.
    Returns (added, refreshed, left_alone).
    """
    ws, col = open_signals_tab(spreadsheet)
    rows = ws.get_all_values(value_render_option="FORMULA")
    cells = []

    existing = {}
    for number, row in enumerate(rows[1:], start=2):
        ticker = str(_get_cell(row, col["Ticker"])).strip().upper()
        if not ticker:
            continue
        # Rows from before this feature, or typed by hand, still need formulas
        for name, formula in _result_formulas(col, number).items():
            if _get_cell(row, col[name]) == "":
                cells.append((number, col[name], formula))
        # Rows from before this feature all came from the Saturday job
        row_source = _get_cell(row, col["Source"]) or "Saturday"
        key = (to_date(_get_cell(row, col["Run_Date"])), ticker, row_source)
        traded = any(_get_cell(row, col[name]) != "" for name in TRADE_COLUMNS)
        existing.setdefault(key, []).append((number, traded))

    next_row = len(rows) + 1
    added = refreshed = left_alone = 0
    for signal in signals:
        matches = existing.get((to_date(signal["Run_Date"]), signal["Ticker"], source), [])
        if any(traded for _, traded in matches):
            left_alone += 1
            continue
        if matches:
            number = matches[0][0]
            refreshed += 1
        else:
            number = next_row
            next_row += 1
            added += 1
            for name, formula in _result_formulas(col, number).items():
                cells.append((number, col[name], formula))
        values = {**signal, "Source": source}
        for name in SIGNAL_COLUMNS:
            cells.append((number, col[name], values.get(name, "")))

    if next_row - 1 > ws.row_count:
        ws.add_rows(next_row - 1 - ws.row_count + 100)
    _write_cells(ws, cells)
    return added, refreshed, left_alone


def is_option(instrument):
    """Options are kept apart from the weekly limit and time limit, which are for stocks."""
    return "OPTION" in str(instrument).upper()


def overdue_trades(spreadsheet, today, max_days):
    """Open stock BUYs held for max_days weekdays or more, as (ticker, entry date, days)."""
    try:
        ws = spreadsheet.worksheet(SIGNALS_TAB)
    except gspread.WorksheetNotFound:
        return []
    rows = ws.get_all_values(value_render_option="UNFORMATTED_VALUE")
    headers = [str(h).strip() for h in rows[0]] if rows else []
    needed = ("Ticker", "Setup_Type", "Traded", "Instrument", "Entry_Date", "Exit_Date", "Exit_Price")
    if any(name not in headers for name in needed):
        return []
    overdue = []
    for row in rows[1:]:
        cell = {name: _get_cell(row, headers.index(name)) for name in needed}
        entered = to_date(cell["Entry_Date"])
        is_open = cell["Exit_Date"] == "" and cell["Exit_Price"] == ""
        if (
            str(cell["Traded"]).strip().upper() != "YES" or cell["Setup_Type"] not in ("TREND", "DIP")
            or is_option(cell["Instrument"]) or not is_open or entered is None or entered > today
        ):
            continue
        held = sum(1 for n in range((today - entered).days) if (entered + timedelta(days=n)).weekday() < 5)
        if held >= max_days:
            overdue.append((cell["Ticker"], entered, held))
    return overdue


def indicator_values(payload, rec):
    """Indicator columns for one signal. Blank where a value is unknown or option data didn't load."""
    options = payload.get("options_loaded", False)
    # The engine uses exactly these numbers when one of the option values is missing
    has_iv = options and (payload.get("iv_hv_spread") or payload.get("skew_pct"))
    has_put_call = options and payload.get("pcr") != 0.85
    values = {
        "Score": rec.get("net_score") if options else None,
        "RSI": payload.get("rsi"),
        "Bollinger": payload.get("bollinger_pos"),
        "ATR_Pct": payload.get("atr_pct"),
        "Dist_200_Pct": payload.get("dist_sma_200_pct"),
        "VIX": payload.get("vix"),
        "Beta": payload.get("beta"),
        "IV_HV": payload.get("iv_hv_spread") if has_iv else None,
        "Put_Call": payload.get("pcr") if has_put_call else None,
        "Skew": payload.get("skew_pct") if has_iv else None,
        "Verdict": payload.get("market_verdict") if options else None,
    }
    return {name: "" if value is None else value for name, value in values.items()}


def open_trades(spreadsheet):
    """Every trade you logged and haven't closed, with the details still missing from its row."""
    ws, col = open_signals_tab(spreadsheet)
    found = []
    for row in ws.get_all_values(value_render_option="UNFORMATTED_VALUE")[1:]:
        cell = {name: _get_cell(row, col[name]) for name in ("Ticker", "Stop_Loss", "Target_Price", *TRADE_COLUMNS)}
        traded = str(cell["Traded"]).strip().upper()
        started = traded == "YES" or (traded == "" and any(cell[name] != "" for name in TRADE_COLUMNS))
        if not started or cell["Exit_Date"] != "" or cell["Exit_Price"] != "":
            continue
        trade = {
            "ticker": str(cell["Ticker"]).strip().upper(),
            "option": is_option(cell["Instrument"]),
            "entered": to_date(cell["Entry_Date"]),
            "stop": to_number(cell["My_Stop"]) or to_number(cell["Stop_Loss"]) or None,
            "target": to_number(cell["My_Target"]) or to_number(cell["Target_Price"]) or None,
            "own_levels": cell["My_Stop"] != "" or cell["My_Target"] != "",
        }
        missing = [name for name in ("Traded", "Instrument") if cell[name] == ""]
        missing += [name for name in ("Entry_Price", "Quantity") if to_number(cell[name]) is None]
        if trade["entered"] is None:
            missing.append("Entry_Date")
        if trade["option"]:
            missing += ["Option_Expiry"] if to_date(cell["Option_Expiry"]) is None else []
        else:
            for name, key in (("My_Stop", "stop"), ("My_Target", "target")):
                unreadable = cell[name] != "" and to_number(cell[name]) is None
                missing += [name] if trade[key] is None or unreadable else []
        found.append({**trade, "missing": missing})
    return found


def options_to_sell(spreadsheet, today, days_before):
    """Open options close to expiry, as (ticker, expiry date, days left), soonest first."""
    ws, col = open_signals_tab(spreadsheet)
    found = []
    for row in ws.get_all_values(value_render_option="UNFORMATTED_VALUE")[1:]:
        cell = {name: _get_cell(row, col[name]) for name in ("Ticker", *TRADE_COLUMNS)}
        is_open = cell["Exit_Date"] == "" and cell["Exit_Price"] == ""
        if str(cell["Traded"]).strip().upper() != "YES" or not is_option(cell["Instrument"]) or not is_open:
            continue
        expiry = to_date(cell["Option_Expiry"])
        if expiry and (expiry - today).days <= days_before:
            found.append((cell["Ticker"], expiry, (expiry - today).days))
    return sorted(found, key=lambda f: (f[1], f[0]))


def week_usage(spreadsheet, today):
    """Return (dollars, number of stock trades) since Monday, and the tickers with an open one."""
    ws, col = open_signals_tab(spreadsheet)
    monday = today - timedelta(days=today.weekday())
    dollars, trades, open_tickers = 0.0, 0, set()
    for row in ws.get_all_values(value_render_option="UNFORMATTED_VALUE")[1:]:
        if str(_get_cell(row, col["Traded"])).strip().upper() != "YES" or is_option(_get_cell(row, col["Instrument"])):
            continue
        if _get_cell(row, col["Exit_Date"]) == "" and _get_cell(row, col["Exit_Price"]) == "":
            open_tickers.add(str(_get_cell(row, col["Ticker"])).strip().upper())
        entered = to_date(_get_cell(row, col["Entry_Date"]))
        if entered and entered >= monday:
            trades += 1
            dollars += to_number(_get_cell(row, col["Invested_USD"])) or 0.0
    return dollars, trades, open_tickers
