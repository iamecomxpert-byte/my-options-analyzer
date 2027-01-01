import json
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape

import gspread
from google.oauth2.service_account import Credentials

import buy_news
import trade_log
from analysis_engine import AnalyzerConfig, evaluate_ticker, fetch_market_context, select_daily_list
from market_note import market_line


def get_sheet_client():
    creds_json = os.environ["GCP_SERVICE_ACCOUNT_JSON"]
    creds_dict = json.loads(creds_json)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    return gspread.authorize(creds)


def get_or_create_worksheet(spreadsheet, title: str, headers: list[str]):
    try:
        ws = spreadsheet.worksheet(title)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=title, rows=200, cols=max(20, len(headers) + 2))
        ws.append_row(headers)
        return ws

    existing = ws.get_all_values()
    if not existing:
        ws.append_row(headers)
    return ws


def send_email(subject: str, html_body: str, text_body: str):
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


def build_rows(tickers: list[str], cfg: AnalyzerConfig, spy_returns, vix: float, run_date: str) -> list[dict]:
    rows = []
    evaluations = []

    for raw_t in tickers:
        ticker = raw_t.strip().upper()
        if not ticker:
            continue

        try:
            evaluation = evaluate_ticker(ticker, cfg, spy_returns, vix)
        except Exception as exc:  # one bad ticker must not stop the whole email
            print(f"Evaluation error on ticker {len(rows) + 1}: {type(exc).__name__}")
            evaluation = None

        if not evaluation:
            rows.append({
                "Run_Date": run_date,
                "Ticker": ticker,
                "Signal": "NO_DATA",
                "Alloc_USD": 0.0,
                "Spot": "",
                "Entry_Low": "",
                "Entry_High": "",
                "Stop_Loss": "",
                "Target_Price": "",
                "Gate_Status": "NO_DATA",
                "Reason": "No data returned",
                "bucket": "WATCH",
                "score": 0.0,
            })
            continue

        payload, rec = evaluation["payload"], evaluation["rec"]
        row = {
            "Run_Date": run_date,
            "Ticker": ticker,
            "Signal": f"{rec['signal_bucket']} | {rec['recommendation']}",
            "Alloc_USD": 0.0,
            "Spot": payload["price"],
            "Entry_Low": rec["entry_zone_low"],
            "Entry_High": rec["entry_zone_high"],
            "Stop_Loss": rec["stop_loss"],
            "Target_Price": rec["target_price"],
            "Gate_Status": payload["gate_status"],
            "Reason": rec["gate_reason"] + (
                " | Option data was missing, so its place in the list may be off"
                if rec["setup_type"] and not rec["options_loaded"] else ""
            ),
            "Setup_Type": rec.get("setup_type", ""),
            "Entry_Status": rec.get("entry_status", ""),
            "Max_Hold_Days": rec.get("max_hold_days") or "",
            **trade_log.indicator_values(payload, rec),
            "bucket": rec["signal_bucket"],
            "score": rec["net_score"],
        }
        rows.append(row)
        evaluations.append({"ticker": ticker, "rec": rec, "row": row})

    # Rank the BUYs and keep the best few that fit the budget
    shortlist, also_qualified, practice = select_daily_list(evaluations, cfg)
    for item in shortlist:
        item["row"]["Alloc_USD"] = item["alloc_usd"]
        rec = item["rec"]
        item["row"]["Reason"] = (
            f"{rec['entry_status']} | Target {rec['target_price']} | "
            f"Close after {rec['max_hold_days']} trading days | {item['row']['Reason']}"
        )
    for item in also_qualified:
        item["row"]["Reason"] = f"Also qualified, outside the shortlist | {item['row']['Reason']}"

    for item in practice:
        rec = item["rec"]
        hold = f"Close after {rec['max_hold_days']} trading days | " if rec["max_hold_days"] else ""
        item["row"]["practice"] = True
        item["row"]["Reason"] = (
            f"Practice trade, no money | {rec['entry_status']} | Target {rec['target_price']} | "
            f"{hold}{item['row']['Reason']}"
        )

    # Shortlist first, then other BUYs, almost ready and the rest
    order = {"BUY": 0, "ALMOST": 1}
    rows.sort(key=lambda r: (order.get(r["bucket"], 2), r["Alloc_USD"] <= 0, r.get("practice", False), r.get("Setup_Type") != "DIP", -r["score"], r["Ticker"]))
    return rows


def main():
    dry_run = os.environ.get("DRY_RUN", "").strip().lower() in ("1", "true", "yes")
    sheet_id = os.environ["SHEETS_SPREADSHEET_ID"]
    client = get_sheet_client()
    spreadsheet = client.open_by_key(sheet_id)

    if dry_run:
        # Only read: don't create the tab if it is missing
        watchlist_ws = spreadsheet.worksheet("Watchlist")
    else:
        watchlist_ws = get_or_create_worksheet(
            spreadsheet,
            "Watchlist",
            ["Ticker", "Active (Yes/No)", "Status", "Last_Signal", "Last_Alert_Date"],
        )

    wl_rows = watchlist_ws.get_all_values()
    tickers = []
    if len(wl_rows) >= 2:
        headers = [h.strip() for h in wl_rows[0]]
        col = {name: idx for idx, name in enumerate(headers)}
        for row in wl_rows[1:]:
            t_idx = col.get("Ticker")
            a_idx = col.get("Active (Yes/No)")
            ticker = row[t_idx].strip().upper() if t_idx is not None and t_idx < len(row) else ""
            active = row[a_idx].strip().upper() if a_idx is not None and a_idx < len(row) else "YES"
            if ticker and active in ("YES", "Y", "TRUE", "1", ""):
                tickers.append(ticker)

    if not tickers:
        tickers = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "PLTR"]

    run_date = datetime.utcnow().strftime("%Y-%m-%d")

    spy_returns, vix = fetch_market_context()

    cfg = AnalyzerConfig(
        weekly_budget=500.0,
        max_positions_per_week=2,
        proxy_mode=True,
        require_exit_alarms=True,
    )

    signal_rows = build_rows(tickers, cfg, spy_returns, vix, run_date)

    if dry_run:
        print("Dry run: nothing written to the sheet and no email sent.")
        for r in signal_rows:
            print(r)
        return

    added, refreshed, left_alone = trade_log.record_signals(spreadsheet, signal_rows, "Saturday")

    buy_rows = [r for r in signal_rows if r["Alloc_USD"] > 0]
    other_rows = [r for r in signal_rows if r["bucket"] == "BUY" and r["Alloc_USD"] <= 0 and not r.get("practice")]
    practice_rows = [r for r in signal_rows if r.get("practice")]
    # Headlines are for the email only. They don't change a decision and aren't written to the sheet.
    headlines = buy_news.fetch_headlines([r["Ticker"] for r in buy_rows + other_rows])
    news_note = buy_news.NEWS_NOTE if headlines else ""
    almost_rows = [r for r in signal_rows if r["bucket"] == "ALMOST"]
    watch_rows = [r for r in signal_rows if r["bucket"] not in ("BUY", "ALMOST")]

    subject = (
        f"Saturday Signals ({run_date}) — {len(buy_rows)} BUY / {len(other_rows)} ALSO QUALIFIED / "
        f"{len(practice_rows)} PRACTICE / "
        f"{len(almost_rows)} ALMOST / {len(watch_rows)} WATCH"
    )

    def html_table(title, items):
        return f"""
    <h3>{title}</h3>
    <table border="1" cellpadding="6" cellspacing="0">
      <tr><th>Ticker</th><th>Signal</th><th>Alloc</th><th>Entry Zone</th><th>Stop</th><th>Reason</th></tr>
      {fmt_html_rows(items)}
    </table>"""

    def fmt_html_rows(items):
        if not items:
            return "<tr><td colspan='6'>None</td></tr>"
        out = []
        for r in items:
            news = buy_news.news_html(headlines[r["Ticker"]]) if r["Ticker"] in headlines else ""
            out.append(
                f"<tr><td><b>{r['Ticker']}</b></td><td>{r['Signal']}</td>"
                f"<td>${r['Alloc_USD']:.0f}</td><td>{r['Entry_Low']}-{r['Entry_High']}</td>"
                f"<td>{r['Stop_Loss']}</td><td>{r['Reason']}{news}</td></tr>"
            )
        return "".join(out)

    html_body = f"""
    <h2>Saturday Signals Digest ({run_date})</h2>
    <p><b>{escape(market_line(spy_returns))}</b></p>
    <p><b>VIX:</b> {vix:.1f} | <b>Weekly Budget:</b> ${cfg.weekly_budget:.0f}</p>
    <p>{news_note}</p>
    {html_table("🟢 BUY List", buy_rows)}
    {html_table("🟢 Also Qualified", other_rows)}
    {html_table("🔵 Practice Trades ($0, no money in)", practice_rows)}
    {html_table("🟡 Almost Ready", almost_rows)}
    {html_table("⚪ Watch / Avoid", watch_rows)}
    <p><i>Prices are Friday's close. Check Monday's daily email before you buy.</i></p>
    <p><i>Reminder: Always set stop-loss and profit-booking alarms immediately upon entering a position.</i></p>
    """

    text_lines = [f"Saturday Signals Digest ({run_date}) | VIX: {vix:.1f}", market_line(spy_returns), "", "BUY CANDIDATES:"]
    if news_note:
        text_lines.append(news_note)
    for r in buy_rows:
        text_lines.append(
            f"- {r['Ticker']}: {r['Signal']} | ${r['Alloc_USD']:.0f} | Entry {r['Entry_Low']}-{r['Entry_High']} | Stop {r['Stop_Loss']} | {r['Reason']}"
            + buy_news.news_text(headlines[r["Ticker"]])
        )
    if not buy_rows:
        text_lines.append("- None")
    for title, items in (("ALSO QUALIFIED", other_rows), ("PRACTICE TRADES", practice_rows), ("ALMOST READY", almost_rows), ("WATCH / AVOID", watch_rows)):
        text_lines.extend(["", f"{title}:"])
        text_lines.extend(
            f"- {r['Ticker']}: {r['Signal']} | {r['Reason']}"
            + (buy_news.news_text(headlines[r["Ticker"]]) if r["Ticker"] in headlines else "")
            for r in items
        )
        if not items:
            text_lines.append("- None")
    text_lines.extend(["", "Prices are Friday's close. Check Monday's daily email before you buy."])
    text_body = "\n".join(text_lines)

    send_email(subject, html_body, text_body)
    print(
        f"Done. Added {added} rows, refreshed {refreshed}, left {left_alone} with trades alone. "
        f"Sent email: {subject}"
    )


if __name__ == "__main__":
    main()
