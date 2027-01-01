import json
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape

import gspread
import yfinance as yf
from google.oauth2.service_account import Credentials

import buy_news
import practice_results
import trade_log
from market_note import market_line
from option_value import SELL_BEFORE_DAYS
from analysis_engine import (
    MAX_HOLD_DAYS,
    AnalyzerConfig,
    evaluate_ticker,
    fetch_market_context,
    select_daily_list,
)


# ---------- Google Sheets Helpers ----------
def get_watchlist_sheet():
    creds_json = os.environ["GCP_SERVICE_ACCOUNT_JSON"]
    sheet_id = os.environ["SHEETS_SPREADSHEET_ID"]
    creds_dict = json.loads(creds_json)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    client = gspread.authorize(creds)
    return client.open_by_key(sheet_id).worksheet("Watchlist")


def parse_float(val):
    try:
        s = str(val).replace("$", "").replace(",", "").strip()
        return float(s) if s else None
    except ValueError:
        return None


def score_note(rec: dict) -> str:
    return "" if rec["options_loaded"] else " | Option data was missing, so its place in the list may be off"


def describe_buy(ticker: str, rec: dict, live_price: float | None, alloc_usd: float) -> str:
    spot = f"${live_price:.2f}" if live_price is not None else "N/A"
    zone = f"{rec['entry_zone_low']}-{rec['entry_zone_high']}"
    action = "BUY NOW" if rec["entry_status"] == "BUY NOW" else f"WAIT for {zone}"
    if rec["is_practice"]:
        size = "$0 practice"
    else:
        size = f"${alloc_usd:.0f}" if alloc_usd > 0 else "$0 (outside the shortlist or weekly limit)"
    hold = f" | Close after {rec['max_hold_days']} trading days" if rec["max_hold_days"] else ""
    return (
        f"{ticker}: {rec['recommendation']} | {action} | {size} | Spot: {spot} | "
        f"Entry: {zone} | Stop: {rec['stop_loss']} | Target: {rec['target_price']}{hold} | "
        f"{rec['gate_reason']}{score_note(rec)}"
    )


# ---------- Email Helper ----------
def send_summary_email(subject: str, html_body: str, text_body: str):
    gmail_user = os.environ["GMAIL_USER"]
    gmail_pass = os.environ["GMAIL_APP_PASSWORD"].replace(" ", "")

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = gmail_user
    msg["To"] = gmail_user
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_user, gmail_pass)
        server.sendmail(gmail_user, gmail_user, msg.as_string())


def check_exit(trade):
    """Compare one logged stock trade with its stop and target. Returns (price, alert or "")."""
    hist = yf.Ticker(trade["ticker"]).history(period="5d").dropna(subset=["Close"])
    price = float(hist["Close"].iloc[-1])
    low = high = price
    if trade["entered"] and "Low" in hist and "High" in hist:
        # This job runs once a day, so also look for a level touched since the last run
        recent = hist[[stamp.date() > trade["entered"] for stamp in hist.index]].tail(2)
        low, high = min([price, *recent["Low"].dropna()]), max([price, *recent["High"].dropna()])
    stop, target = trade["stop"], trade["target"]
    if stop is not None and low <= stop:
        return price, f"STOP HIT, your stop is ${stop:.2f}, the low was ${low:.2f} and the price is now ${price:.2f}"
    if target is not None and high >= target:
        return price, f"TARGET HIT, your target is ${target:.2f}, the high was ${high:.2f} and the price is now ${price:.2f}"
    return price, ""


# ---------- Main Tracker ----------
def main():
    sheet = get_watchlist_sheet()
    rows = sheet.get_all_values()
    if len(rows) < 2:
        print("Watchlist is empty.")
        return

    headers = [h.strip() for h in rows[0]]
    col = {name: idx for idx, name in enumerate(headers)}

    def cell(row, name):
        idx = col.get(name)
        return row[idx].strip() if idx is not None and idx < len(row) else ""

    today_str = datetime.utcnow().strftime("%Y-%m-%d")

    # Shared market context (fetched once per run)
    spy_returns, vix = fetch_market_context()

    # Match your analyzer config
    cfg = AnalyzerConfig(
        weekly_budget=500.0,
        max_positions_per_week=2,
        proxy_mode=True,
        require_exit_alarms=True,
    )

    # What you have already used this week, from the trades you logged in the sheet
    limit_note = ""
    try:
        spent, trades, open_tickers = trade_log.week_usage(sheet.spreadsheet, datetime.utcnow().date())
    except Exception as exc:  # must not stop the email
        print(f"Could not read this week's trades: {type(exc).__name__}")
        spent, trades, open_tickers = 0.0, 0, set()
        limit_note = "Could not read this week's trades, so check your weekly limit yourself."

    evaluations = []
    exit_alerts = []
    to_fix = []  # gaps that would make you miss an alert
    entered_gaps = {}
    watched = set()  # stocks whose stop and target are checked from the Watchlist tab
    almost_ready = []
    watchlist_summary = []
    updates = []

    for r_idx, row in enumerate(rows[1:], start=2):
        ticker = cell(row, "Ticker").upper()
        active = cell(row, "Active (Yes/No)").upper()
        if not ticker or active not in ("YES", "Y", "TRUE", "1"):
            continue

        status = (cell(row, "Status") or "WATCH").upper()
        active_stop = parse_float(cell(row, "Active_Stop"))
        active_target = parse_float(cell(row, "Active_Target"))

        try:
            t_hist = yf.Ticker(ticker).history(period="5d")
            live_price = (
                float(t_hist["Close"].dropna().iloc[-1])
                if (t_hist is not None and not t_hist.empty and "Close" in t_hist)
                else None
            )
        except Exception as exc:
            print(f"[{ticker}] price fetch error: {exc}")
            live_price = None

        # --- Case 1: Active/Entered position -> monitor Stop Loss & Target ---
        if status == "ENTERED":
            if live_price is not None and active_stop is not None and active_target is not None:
                watched.add(ticker)
            else:
                entered_gaps[ticker] = "no price today" if live_price is None else "no Active_Stop or Active_Target in the Watchlist tab"
            if live_price is not None:
                if active_stop is not None and live_price <= active_stop:
                    exit_alerts.append(
                        f"{ticker}: STOP HIT at ${live_price:.2f} (Stop: ${active_stop:.2f})"
                    )
                    updates.append((r_idx, "Last_Signal", f"STOP HIT @ ${live_price:.2f}"))
                    updates.append((r_idx, "Last_Alert_Date", today_str))
                elif active_target is not None and live_price >= active_target:
                    exit_alerts.append(
                        f"{ticker}: TARGET HIT at ${live_price:.2f} (Target: ${active_target:.2f})"
                    )
                    updates.append((r_idx, "Last_Signal", f"TARGET HIT @ ${live_price:.2f}"))
                    updates.append((r_idx, "Last_Alert_Date", today_str))
                else:
                    updates.append((r_idx, "Last_Signal", f"HOLD @ ${live_price:.2f}"))
                    watchlist_summary.append(
                        f"{ticker} [ENTERED] — ${live_price:.2f} (Stop: {active_stop}, Target: {active_target})"
                    )
            continue

        # --- Case 2: not in a position -> get the final decision ---
        try:
            evaluation = evaluate_ticker(ticker, cfg, spy_returns, vix)
        except Exception as exc:  # one bad ticker must not stop the exit alerts and email
            print(f"Evaluation error on watchlist row {r_idx}: {type(exc).__name__}")
            evaluation = None

        if not evaluation:
            watchlist_summary.append(f"{ticker} [{status}] — No signal data")
            continue

        rec = evaluation["rec"]
        updates.append((r_idx, "Last_Signal", f"{rec['signal_bucket']} | {rec['recommendation']}"))

        if rec["signal_bucket"] == "BUY" and ticker in open_tickers:
            watchlist_summary.append(f"{ticker} — still a BUY, but you already have an open trade in it")
            continue

        if rec["signal_bucket"] == "BUY":
            evaluations.append(
                {
                    "ticker": ticker, "rec": rec, "payload": evaluation["payload"],
                    "row": r_idx, "status": status, "live_price": live_price,
                }
            )
            continue

        if status == "ALERTED_BUY":
            updates.append((r_idx, "Status", "WATCH"))
        line = f"{ticker} — {rec['recommendation']} ({rec['gate_reason']})"
        if rec["signal_bucket"] == "ALMOST":
            almost_ready.append(line)
        else:
            watchlist_summary.append(line)

    # Rank the BUYs and keep the best few that fit the budget
    shortlist, also_qualified, practice = select_daily_list(evaluations, cfg, spent, trades)
    if not limit_note:
        limit_note = f"This week so far: {trades} of {cfg.max_positions_per_week} trades, ${spent:.0f} of ${cfg.weekly_budget:.0f}."
    new_buys = [describe_buy(e["ticker"], e["rec"], e["live_price"], e["alloc_usd"]) for e in shortlist]
    other_buys = [describe_buy(e["ticker"], e["rec"], e["live_price"], 0.0) for e in also_qualified]
    practice_buys = [describe_buy(e["ticker"], e["rec"], e["live_price"], 0.0) for e in practice]
    # Headlines sit beside each BUY for you to read. They don't change the list above.
    headlines = buy_news.fetch_headlines([e["ticker"] for e in shortlist + also_qualified])
    new_news = [headlines.get(e["ticker"]) for e in shortlist]
    other_news = [headlines.get(e["ticker"]) for e in also_qualified]
    for e in shortlist:
        updates.append((e["row"], "Status", "ALERTED_BUY"))
        updates.append((e["row"], "Last_Alert_Date", today_str))
    for e in also_qualified + practice:
        if e["status"] == "ALERTED_BUY":
            updates.append((e["row"], "Status", "WATCH"))

    buy_signals = [
        {
            "Run_Date": today_str,
            "Ticker": e["ticker"],
            "Signal": f"{e['rec']['signal_bucket']} | {e['rec']['recommendation']}",
            "Alloc_USD": e["alloc_usd"],
            "Spot": e["live_price"] if e["live_price"] is not None else e["payload"]["price"],
            "Entry_Low": e["rec"]["entry_zone_low"],
            "Entry_High": e["rec"]["entry_zone_high"],
            "Stop_Loss": e["rec"]["stop_loss"],
            "Target_Price": e["rec"]["target_price"],
            "Gate_Status": e["payload"]["gate_status"],
            "Reason": f"{e['rec']['entry_status']} | {e['rec']['gate_reason']}",
            "Setup_Type": e["rec"].get("setup_type", ""),
            "Entry_Status": e["rec"].get("entry_status", ""),
            "Max_Hold_Days": e["rec"].get("max_hold_days") or "",
            **trade_log.indicator_values(e["payload"], e["rec"]),
        }
        for e in shortlist + also_qualified + practice
    ]

    try:
        for ticker, entered, held in trade_log.overdue_trades(
            sheet.spreadsheet, datetime.utcnow().date(), MAX_HOLD_DAYS
        ):
            exit_alerts.append(f"{ticker}: TIME LIMIT, trade from {entered} held about {held} trading days")
    except Exception as exc:  # must not stop the email
        print(f"Could not check the time limit: {type(exc).__name__}")
        to_fix.append("The time limit on open trades could not be checked today, so check it yourself.")

    try:
        for ticker, expiry, days_left in trade_log.options_to_sell(
            sheet.spreadsheet, datetime.utcnow().date(), SELL_BEFORE_DAYS
        ):
            if days_left < 0:
                exit_alerts.append(f"{ticker}: OPTION EXPIRED on {expiry}. Fill in its exit in the sheet")
            else:
                exit_alerts.append(f"{ticker}: SELL OPTION, it expires on {expiry} ({days_left} days left)")
    except Exception as exc:  # must not stop the email
        print(f"Could not check option expiry dates: {type(exc).__name__}")
        to_fix.append("Option expiry dates could not be checked today, so check them yourself.")

    # Stops and targets of the stock trades you logged in the Saturday_Signals tab
    try:
        logged = trade_log.open_trades(sheet.spreadsheet)
    except Exception as exc:  # must not stop the email
        print(f"Could not read the logged trades: {type(exc).__name__}")
        logged = []
        to_fix.append("Your logged trades could not be read today, so check their stops and targets yourself.")
    for trade in logged:
        ticker = trade["ticker"]
        if trade["missing"]:
            to_fix.append(f"{ticker}: fill in {', '.join(trade['missing'])} on its row in Saturday_Signals")
        if trade["option"] or (ticker in watched and not trade["own_levels"]):
            continue
        try:
            price, alert = check_exit(trade)
        except Exception as exc:
            print(f"Could not check a logged trade: {type(exc).__name__}")
            to_fix.append(f"{ticker}: no price today, so check its stop and target yourself")
            entered_gaps.pop(ticker, None)
            continue
        if trade["stop"] is not None and trade["target"] is not None:
            entered_gaps.pop(ticker, None)
        if alert:
            exit_alerts.append(f"{ticker}: {alert}. Once sold, fill in its exit in the sheet")
        else:
            levels = [f"${v:.2f}" if v is not None else "missing" for v in (trade["stop"], trade["target"])]
            watchlist_summary.insert(0, f"{ticker} [YOUR TRADE] — ${price:.2f} (watching stop {levels[0]}, target {levels[1]})")
    to_fix += [f"{ticker}: {gap}, so its stop and target were not fully checked" for ticker, gap in entered_gaps.items()]

    # Write updates back to Watchlist in one request, because Google allows only about
    # 60 separate changes a minute
    cells = [(row_num, col[name], value) for row_num, name, value in updates if name in col]
    try:
        trade_log._write_cells(sheet, cells)
    except Exception as exc:  # must not stop the email, which carries the exit alerts
        print(f"Could not update the Watchlist: {type(exc).__name__}")
        watchlist_summary.append("The Watchlist tab could not be updated today.")

    # Record new BUYs next to the Saturday ones. A problem here must not stop
    # the email, because it also carries the exit alerts.
    if buy_signals:
        try:
            trade_log.record_signals(sheet.spreadsheet, buy_signals, "Daily")
        except Exception as exc:
            print(f"Could not record BUYs in the sheet: {exc}")
            watchlist_summary.append(
                "Today's BUYs could not be recorded in the Saturday_Signals tab. See the job log."
            )

    # Work out how past BUYs would have done. This must not stop the email either.
    try:
        no_prices = practice_results.update_practice_results(sheet.spreadsheet)
        if no_prices:
            watchlist_summary.append(f"No prices for the practice results of: {', '.join(no_prices)}")
    except Exception as exc:
        print(f"Could not update the practice results: {type(exc).__name__}")
        watchlist_summary.append("Practice trade results could not be updated today.")

    # Build & send Daily Summary email
    subject = f"Daily Options Tracker Summary ({today_str})"
    if new_buys or exit_alerts:
        subject = f"[ACTION] {len(new_buys)} BUY / {len(exit_alerts)} EXIT — {subject}"
    if to_fix:
        subject = f"[{len(to_fix)} TO FIX] {subject}"

    def fmt_list(items, empty_msg):
        if not items:
            return f"<li>{empty_msg}</li>"
        return "".join(f"<li>{item}</li>" for item in items)

    def with_news(lines, news, show):
        return [line + show(stories) for line, stories in zip(lines, news)]

    news_note = buy_news.NEWS_NOTE if shortlist or also_qualified else ""
    html_body = f"""
    <h2>Daily Options &amp; Entry Tracker ({today_str})</h2>
    <p><b>{escape(market_line(spy_returns))}</b></p>
    <p><b>VIX:</b> {vix:.1f}</p>
    <h3>🚨 Exit Alerts (Stop Loss / Target Hit / Time Limit / Option Expiry)</h3>
    <ul>{fmt_list(exit_alerts, "No exit triggers hit today.")}</ul>
    <h3>⚠️ Fix These, or You May Miss an Alert</h3>
    <ul>{fmt_list(to_fix, "Nothing to fix.")}</ul>
    <h3>🟢 Today's BUY List (up to {cfg.max_positions_per_week} new trades and ${cfg.weekly_budget:.0f} a week)</h3>
    <p>{limit_note} {news_note}</p>
    <ul>{fmt_list(with_news(new_buys, new_news, buy_news.news_html), "No BUY signals today.")}</ul>
    <h3>🟢 Also Qualified</h3>
    <ul>{fmt_list(with_news(other_buys, other_news, buy_news.news_html), "None.")}</ul>
    <h3>🔵 Practice Trades ($0, no money in)</h3>
    <ul>{fmt_list(practice_buys, "None.")}</ul>
    <h3>🟡 Almost Ready</h3>
    <ul>{fmt_list(almost_ready, "None.")}</ul>
    <h3>🟡 Watchlist &amp; Active Positions</h3>
    <ul>{fmt_list(watchlist_summary, "No other active tickers.")}</ul>
    <p><i>Reminder: Always set stop-loss and profit-booking alarms immediately upon entering a position.</i></p>
    """

    text_body = (
        f"Daily Options & Entry Tracker ({today_str}) | VIX: {vix:.1f}\n{market_line(spy_returns)}\n\n"
        f"EXIT ALERTS:\n" + ("\n".join(exit_alerts) or "None") + "\n\n"
        f"FIX THESE, OR YOU MAY MISS AN ALERT:\n" + ("\n".join(to_fix) or "None") + "\n\n"
        f"TODAY'S BUY LIST:\n{limit_note} {news_note}\n" + ("\n".join(with_news(new_buys, new_news, buy_news.news_text)) or "None") + "\n\n"
        f"ALSO QUALIFIED:\n" + ("\n".join(with_news(other_buys, other_news, buy_news.news_text)) or "None") + "\n\n"
        f"PRACTICE TRADES ($0, NO MONEY IN):\n" + ("\n".join(practice_buys) or "None") + "\n\n"
        f"ALMOST READY:\n" + ("\n".join(almost_ready) or "None") + "\n\n"
        f"WATCHLIST:\n" + ("\n".join(watchlist_summary) or "None") + "\n\n"
        f"Reminder: Always set stop-loss and profit-booking alarms immediately upon entering a position."
    )

    send_summary_email(subject, html_body, text_body)
    print(f"Done. Sent email: {subject}")


if __name__ == "__main__":
    main()
