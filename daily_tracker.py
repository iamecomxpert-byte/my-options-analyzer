import json
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import gspread
import yfinance as yf
from google.oauth2.service_account import Credentials

import analysis_engine as ae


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
    spy_hist = yf.Ticker("SPY").history(period="1y")
    spy_returns = spy_hist["Close"].pct_change().dropna()
    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = float(vix_hist["Close"].iloc[-1]) if not vix_hist.empty else 18.0

    # Match your analyzer config
    cfg = ae.AnalyzerConfig() if hasattr(ae, "AnalyzerConfig") else None
    rec_fn = getattr(ae, "get_trading_recommendation", None)

    new_buys = []
    exit_alerts = []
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
        last_alert_date = cell(row, "Last_Alert_Date")

        try:
            # Fast price check for ENTERED positions
            t_hist = yf.Ticker(ticker).history(period="5d")
            live_price = float(t_hist["Close"].iloc[-1]) if not t_hist.empty else None
        except Exception as exc:
            print(f"[{ticker}] price fetch error: {exc}")
            live_price = None

        # --- Case 1: Active/Entered position -> monitor Stop Loss & Target ---
        if status == "ENTERED":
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

        # --- Case 2: WATCH / ALERTED_BUY -> run signal engine ---
        if cfg is not None and rec_fn is not None and hasattr(ae, "analyze_ticker"):
            result = ae.analyze_ticker(ticker, cfg, rec_fn, spy_returns, vix)
        else:
            result = None

        if not result:
            watchlist_summary.append(f"{ticker} [{status}] — No signal data")
            continue

        payload, rec = result
        rec_text = str(rec.get("recommendation", "WAIT"))
        bucket = str(
            rec.get("signal_bucket")
            or ("BUY" if "BUY" in rec_text else ("SELL" if "AVOID" in rec_text else "WATCH"))
        )
        entry_low = rec.get("entry_zone_low", "")
        entry_high = rec.get("entry_zone_high", "")
        stop_loss = rec.get("stop_loss", "")
        target = rec.get("target_price", "")

        signal_label = f"{bucket} | {rec_text}"
        updates.append((r_idx, "Last_Signal", signal_label))

        if bucket == "BUY":
            if status != "ALERTED_BUY" or last_alert_date != today_str:
                new_buys.append(
                    f"{ticker}: {rec_text} | Spot: ${live_price:.2f} | "
                    f"Entry: {entry_low}-{entry_high} | Stop: {stop_loss} | Target: {target}"
                )
                updates.append((r_idx, "Status", "ALERTED_BUY"))
                updates.append((r_idx, "Last_Alert_Date", today_str))
        else:
            watchlist_summary.append(
                f"{ticker} [{status}] — {rec_text} | Entry ref: {entry_low}-{entry_high} | Stop: {stop_loss}"
            )

    # Batch-write updates back to Watchlist
    for row_num, col_name, value in updates:
        if col_name in col:
            sheet.update_cell(row_num, col[col_name] + 1, value)

    # Build & send Daily Summary email
    subject = f"Daily Options Tracker Summary ({today_str})"
    if new_buys or exit_alerts:
        subject = f"[ACTION] {len(new_buys)} BUY / {len(exit_alerts)} EXIT — {subject}"

    def fmt_list(items, empty_msg):
        if not items:
            return f"<li>{empty_msg}</li>"
        return "".join(f"<li>{item}</li>" for item in items)

    html_body = f"""
    <h2>Daily Options &amp; Entry Tracker ({today_str})</h2>
    <p><b>VIX:</b> {vix:.1f}</p>
    <h3>🚨 Exit Alerts (Stop Loss / Target Hit)</h3>
    <ul>{fmt_list(exit_alerts, "No exit triggers hit today.")}</ul>
    <h3>🟢 New BUY Signals</h3>
    <ul>{fmt_list(new_buys, "No new BUY signals today.")}</ul>
    <h3>🟡 Watchlist &amp; Active Positions</h3>
    <ul>{fmt_list(watchlist_summary, "No other active tickers.")}</ul>
    <p><i>Reminder: Always set stop-loss and profit-booking alarms immediately upon entering a position.</i></p>
    """

    text_body = (
        f"Daily Options & Entry Tracker ({today_str}) | VIX: {vix:.1f}\n\n"
        f"EXIT ALERTS:\n" + ("\n".join(exit_alerts) or "None") + "\n\n"
        f"NEW BUY SIGNALS:\n" + ("\n".join(new_buys) or "None") + "\n\n"
        f"WATCHLIST:\n" + ("\n".join(watchlist_summary) or "None") + "\n\n"
        f"Reminder: Always set stop-loss and profit-booking alarms immediately upon entering a position."
    )

    send_summary_email(subject, html_body, text_body)
    print(f"Done. Sent email: {subject}")


if __name__ == "__main__":
    main()
