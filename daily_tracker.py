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

try:
    from analysis_engine import combine_two_keys
except ImportError:
    try:
        from saturday_signals import combine_two_keys
    except ImportError:

        def combine_two_keys(
            sat_bucket: str,
            sat_rec: str,
            sat_alloc: float,
            gate_status: str,
            ui_rec: str,
            ui_bucket: str,
            ema_status: str = "",
            sentiment_score: float | None = None,
            ui_alloc: float | None = None,
            allow_conflict_half_size: bool = False,
        ) -> dict:
            sat_b = (sat_bucket or "WATCH").upper()
            ui_b = (ui_bucket or "WATCH").upper()
            gate = (gate_status or "PASS").upper()
            ema_bearish = "BEAR" in (ema_status or "").upper()
            sent_veto = sentiment_score is not None and sentiment_score <= -0.5

            if gate == "BELOW_200SMA" or sat_b == "WATCH":
                return {
                    "final_rec": sat_rec or "🟡 WATCH (BELOW 200SMA)",
                    "final_bucket": "WATCH",
                    "final_alloc": 0.0,
                    "reason": f"Saturday gate ({gate})",
                }
            if sent_veto:
                return {
                    "final_rec": "🔴 AVOID (SENTIMENT)",
                    "final_bucket": "SELL",
                    "final_alloc": 0.0,
                    "reason": f"Sentiment veto ({sentiment_score})",
                }
            if ui_b == "SELL" or gate == "FAIL":
                return {
                    "final_rec": ui_rec or "🔴 AVOID",
                    "final_bucket": "SELL",
                    "final_alloc": 0.0,
                    "reason": f"UI/Gate veto ({ui_b}/{gate})",
                }
            if sat_b == "BUY" and ui_b == "BUY" and not ema_bearish:
                alloc = float(sat_alloc or 0.0)
                if ui_alloc is not None:
                    alloc = min(alloc, float(ui_alloc)) if alloc > 0 else float(ui_alloc)
                return {
                    "final_rec": sat_rec or ui_rec or "🟢 BUY",
                    "final_bucket": "BUY",
                    "final_alloc": alloc,
                    "reason": "Two-key BUY",
                }
            reason = "8/20 EMA bearish" if ema_bearish else f"Conflict ({sat_b} vs {ui_b})"
            return {
                "final_rec": "🟡 WAIT (CONFLICT)",
                "final_bucket": "WATCH",
                "final_alloc": 0.0,
                "reason": reason,
            }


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

        # --- Case 2: WATCH / ALERTED_BUY -> run signal engine + two-key gate ---
        if cfg is not None and rec_fn is not None and hasattr(ae, "analyze_ticker"):
            result = ae.analyze_ticker(ticker, cfg, rec_fn, spy_returns, vix)
        else:
            result = None

        if not result:
            watchlist_summary.append(f"{ticker} [{status}] — No signal data")
            continue

        payload, rec = result
        raw_rec_text = str(rec.get("recommendation", "WAIT"))
        raw_bucket = str(
            rec.get("signal_bucket")
            or ("BUY" if "BUY" in raw_rec_text else ("SELL" if "AVOID" in raw_rec_text else "WATCH"))
        )
        raw_alloc = float(rec.get("alloc_usd", 0.0) or 0.0)
        gate_status = str(payload.get("gate_status") or rec.get("gate_status") or "PASS")
        ema_status = infer_ema_status(payload, rec)

        gated = combine_two_keys(
            sat_bucket=raw_bucket,
            sat_rec=raw_rec_text,
            sat_alloc=raw_alloc,
            gate_status=gate_status,
            ui_rec=str(payload.get("ui_rec") or raw_rec_text),
            ui_bucket=str(payload.get("ui_bucket") or raw_bucket),
            ema_status=ema_status,
            sentiment_score=payload.get("sentiment_score"),
            ui_alloc=payload.get("ui_alloc", raw_alloc),
            allow_conflict_half_size=False,
        )

        rec_text = str(gated.get("final_rec", raw_rec_text))
        bucket = str(gated.get("final_bucket", raw_bucket)).upper()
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
