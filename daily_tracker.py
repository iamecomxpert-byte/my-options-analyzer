import json
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import gspread
import pandas as pd
import yfinance as yf
from google.oauth2.service_account import Credentials

import analysis_engine as ae
import trade_log
from analysis_engine import AnalyzerConfig, combine_two_keys, evaluate_two_key_decision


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


def infer_ema_status(payload: dict, rec: dict) -> str:
    ema_status = str(payload.get("ema_status") or rec.get("ema_status") or "").strip()
    if ema_status:
        return ema_status
    factors = rec.get("factor_details") or []
    for item in factors:
        text = str(item)
        if "8/20 EMA" in text and "BEAR" in text.upper():
            return "Bearish"
    return ""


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
    spy_returns = (
        spy_hist["Close"].pct_change().dropna()
        if (spy_hist is not None and not spy_hist.empty and "Close" in spy_hist)
        else pd.Series(dtype=float)
    )

    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = (
        float(vix_hist["Close"].dropna().iloc[-1])
        if (vix_hist is not None and not vix_hist.empty and "Close" in vix_hist)
        else 18.0
    )

    # Match your analyzer config
    cfg = AnalyzerConfig(
        enable_bounce_buy=False,
        weekly_budget=1000.0,
        max_positions_per_week=2,
        proxy_mode=True,
        require_exit_alarms=True,
    )
    rec_fn = getattr(ae, "get_trading_recommendation", None)

    new_buys = []
    buy_signals = []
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

        # --- Case 2: WATCH / ALERTED_BUY -> run unified two-key decision engine ---
        if hasattr(ae, "evaluate_two_key_decision"):
            eval_res = evaluate_two_key_decision(ticker, cfg, spy_returns, vix)
        elif rec_fn is not None and hasattr(ae, "analyze_ticker"):
            fallback_res = ae.analyze_ticker(ticker, cfg, rec_fn, spy_returns, vix)
            if fallback_res:
                p, r = fallback_res
                sat_b = str(r.get("signal_bucket", "WATCH")).upper()
                sat_r = str(r.get("recommendation", "🟡 WATCH"))
                sat_a = float(r.get("alloc_usd", 0.0) or 0.0)
                g_status = str(p.get("gate_status") or "PASS")
                gated_fb = combine_two_keys(
                    sat_bucket=sat_b,
                    sat_rec=sat_r,
                    sat_alloc=sat_a,
                    gate_status=g_status,
                    ui_rec="🟡 WAIT (NO LIVE KEY)",
                    ui_bucket="WATCH",
                    ema_status=infer_ema_status(p, r),
                    sentiment_score=p.get("sentiment_score"),
                    ui_alloc=0.0,
                    allow_conflict_half_size=False,
                )
                merged = dict(r)
                merged["recommendation"] = gated_fb["final_rec"]
                merged["signal_bucket"] = gated_fb["final_bucket"]
                merged["alloc_usd"] = gated_fb["final_alloc"]
                merged["gate_reason"] = gated_fb["reason"]
                eval_res = {"payload": p, "rec": merged, "gated": gated_fb}
            else:
                eval_res = None
        else:
            eval_res = None

        if not eval_res:
            watchlist_summary.append(f"{ticker} [{status}] — No signal data")
            continue

        payload = eval_res["payload"]
        rec = eval_res["rec"]
        gated = eval_res["gated"]

        rec_text = str(gated.get("final_rec") or rec.get("recommendation", "WAIT"))
        bucket = str(gated.get("final_bucket") or rec.get("signal_bucket", "WATCH")).upper()
        gate_reason = str(gated.get("reason", ""))

        entry_low = rec.get("entry_zone_low", "")
        entry_high = rec.get("entry_zone_high", "")
        stop_loss = rec.get("stop_loss", "")
        target = rec.get("target_price", "")

        signal_label = f"{bucket} | {rec_text}"
        updates.append((r_idx, "Last_Signal", signal_label))

        if bucket == "BUY":
            if status != "ALERTED_BUY" or last_alert_date != today_str:
                spot_str = f"${live_price:.2f}" if live_price is not None else "N/A"
                new_buys.append(
                    f"{ticker}: {rec_text} | Spot: {spot_str} | "
                    f"Entry: {entry_low}-{entry_high} | Stop: {stop_loss} | Target: {target}"
                )
                buy_signals.append({
                    "Run_Date": today_str,
                    "Ticker": ticker,
                    "Signal": signal_label,
                    "Alloc_USD": gated.get("final_alloc", rec.get("alloc_usd", "")),
                    "Spot": live_price if live_price is not None else payload.get("price", ""),
                    "Entry_Low": entry_low,
                    "Entry_High": entry_high,
                    "Stop_Loss": stop_loss,
                    "Target_Price": target,
                    "Gate_Status": payload.get("gate_status") or "PASS",
                    "Reason": gate_reason,
                    "Setup_Type": rec.get("setup_type", ""),
                })
                updates.append((r_idx, "Status", "ALERTED_BUY"))
                updates.append((r_idx, "Last_Alert_Date", today_str))
        else:
            if status == "ALERTED_BUY":
                updates.append((r_idx, "Status", "WATCH"))
            watchlist_summary.append(
                f"{ticker} [{bucket}] — {rec_text} ({gate_reason}) | Entry ref: {entry_low}-{entry_high} | Stop: {stop_loss}"
            )

    # Batch-write updates back to Watchlist
    for row_num, col_name, value in updates:
        if col_name in col:
            sheet.update_cell(row_num, col[col_name] + 1, value)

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
