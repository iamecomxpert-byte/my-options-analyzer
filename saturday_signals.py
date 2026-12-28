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
from analysis_engine import AnalyzerConfig, combine_two_keys, evaluate_two_key_decision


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


def build_rows(
    tickers: list[str],
    cfg: AnalyzerConfig,
    spy_returns: pd.Series,
    vix: float,
    run_date: str,
) -> list[dict]:
    rows = []
    rec_fn = getattr(ae, "get_trading_recommendation", None)

    for raw_t in tickers:
        ticker = raw_t.strip().upper()
        if not ticker:
            continue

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
            })
            continue

        payload = eval_res["payload"]
        rec = eval_res["rec"]
        gated = eval_res["gated"]

        final_rec = str(gated.get("final_rec") or rec.get("recommendation", "WATCH"))
        final_bucket = str(gated.get("final_bucket") or rec.get("signal_bucket", "WATCH")).upper()
        final_alloc = float(gated.get("final_alloc") if gated.get("final_alloc") is not None else rec.get("alloc_usd", 0.0) or 0.0)
        reason = str(gated.get("reason") or rec.get("gate_reason") or "")
        gate_status = str(payload.get("gate_status") or "PASS")

        rows.append({
            "Run_Date": run_date,
            "Ticker": ticker,
            "Signal": f"{final_bucket} | {final_rec}",
            "Alloc_USD": round(final_alloc, 2),
            "Spot": payload.get("price", ""),
            "Entry_Low": rec.get("entry_zone_low", ""),
            "Entry_High": rec.get("entry_zone_high", ""),
            "Stop_Loss": rec.get("stop_loss", ""),
            "Target_Price": rec.get("target_price", ""),
            "Gate_Status": gate_status,
            "Reason": reason,
        })

    return rows


def main():
    sheet_id = os.environ["SHEETS_SPREADSHEET_ID"]
    client = get_sheet_client()
    spreadsheet = client.open_by_key(sheet_id)

    watchlist_ws = get_or_create_worksheet(
        spreadsheet,
        "Watchlist",
        ["Ticker", "Active (Yes/No)", "Status", "Last_Signal", "Last_Alert_Date"],
    )
    signals_ws = get_or_create_worksheet(
        spreadsheet,
        "Saturday_Signals",
        [
            "Run_Date",
            "Ticker",
            "Signal",
            "Alloc_USD",
            "Spot",
            "Entry_Low",
            "Entry_High",
            "Stop_Loss",
            "Target_Price",
            "Gate_Status",
            "Reason",
        ],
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

    cfg = AnalyzerConfig(
        enable_bounce_buy=False,
        weekly_budget=1000.0,
        max_positions_per_week=2,
        proxy_mode=True,
        require_exit_alarms=True,
    )

    signal_rows = build_rows(tickers, cfg, spy_returns, vix, run_date)

    # Sort BUYs first by allocation descending
    signal_rows.sort(
        key=lambda r: (0 if str(r["Signal"]).startswith("BUY") else 1, -float(r["Alloc_USD"] or 0.0))
    )

    headers_out = [
        "Run_Date",
        "Ticker",
        "Signal",
        "Alloc_USD",
        "Spot",
        "Entry_Low",
        "Entry_High",
        "Stop_Loss",
        "Target_Price",
        "Gate_Status",
        "Reason",
    ]
    values_to_append = [[r.get(h, "") for h in headers_out] for r in signal_rows]
    if values_to_append:
        signals_ws.append_rows(values_to_append, value_input_option="USER_ENTERED")

    buy_rows = [r for r in signal_rows if str(r["Signal"]).startswith("BUY")]
    watch_rows = [r for r in signal_rows if not str(r["Signal"]).startswith("BUY")]

    subject = f"Saturday Signals ({run_date}) — {len(buy_rows)} BUY / {len(watch_rows)} WATCH"

    def fmt_html_rows(items):
        if not items:
            return "<tr><td colspan='6'>None</td></tr>"
        out = []
        for r in items:
            out.append(
                f"<tr><td><b>{r['Ticker']}</b></td><td>{r['Signal']}</td>"
                f"<td>${r['Alloc_USD']:.0f}</td><td>{r['Entry_Low']}-{r['Entry_High']}</td>"
                f"<td>{r['Stop_Loss']}</td><td>{r['Reason']}</td></tr>"
            )
        return "".join(out)

    html_body = f"""
    <h2>Saturday Signals Digest ({run_date})</h2>
    <p><b>VIX:</b> {vix:.1f} | <b>Weekly Budget:</b> ${cfg.weekly_budget:.0f}</p>
    <h3>🟢 BUY Candidates</h3>
    <table border="1" cellpadding="6" cellspacing="0">
      <tr><th>Ticker</th><th>Signal</th><th>Alloc</th><th>Entry Zone</th><th>Stop</th><th>Reason</th></tr>
      {fmt_html_rows(buy_rows)}
    </table>
    <h3>🟡 Watch / Gated</h3>
    <table border="1" cellpadding="6" cellspacing="0">
      <tr><th>Ticker</th><th>Signal</th><th>Alloc</th><th>Entry Zone</th><th>Stop</th><th>Reason</th></tr>
      {fmt_html_rows(watch_rows)}
    </table>
    <p><i>Reminder: Always set stop-loss and profit-booking alarms immediately upon entering a position.</i></p>
    """

    text_lines = [f"Saturday Signals Digest ({run_date}) | VIX: {vix:.1f}", "", "BUY CANDIDATES:"]
    for r in buy_rows:
        text_lines.append(
            f"- {r['Ticker']}: {r['Signal']} | ${r['Alloc_USD']:.0f} | Entry {r['Entry_Low']}-{r['Entry_High']} | Stop {r['Stop_Loss']} | {r['Reason']}"
        )
    if not buy_rows:
        text_lines.append("- None")
    text_lines.extend(["", "WATCH / GATED:"])
    for r in watch_rows:
        text_lines.append(
            f"- {r['Ticker']}: {r['Signal']} | ${r['Alloc_USD']:.0f} | Gate {r['Gate_Status']} | {r['Reason']}"
        )
    text_body = "\n".join(text_lines)

    send_email(subject, html_body, text_body)
    print(f"Done. Appended {len(values_to_append)} rows and sent email: {subject}")


if __name__ == "__main__":
    main()
