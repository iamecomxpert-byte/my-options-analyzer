from datetime import datetime, timedelta, timezone
import json
import os

from analysis_engine import (
    AnalyzerConfig,
    analyze_ticker,
    get_trading_recommendation,
    resolve_run_mode,
)
try:
    from analysis_engine import combine_two_keys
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
        if sat_b == "SELL" or "AVOID" in (sat_rec or "").upper():
            return {
                "final_rec": "🔴 AVOID",
                "final_bucket": "SELL",
                "final_alloc": 0.0,
                "reason": "Saturday AVOID",
            }
        if ui_b == "SELL" or "AVOID" in (ui_rec or "").upper():
            return {
                "final_rec": "🔴 AVOID (LIVE VETO)",
                "final_bucket": "SELL",
                "final_alloc": 0.0,
                "reason": "Dashboard AVOID veto",
            }
        has_conflict = (ui_b != "BUY") or ema_bearish or sent_veto
        if has_conflict:
            alloc = round(float(sat_alloc or 0.0) * 0.5, 2) if allow_conflict_half_size else 0.0
            reasons = []
            if ui_b != "BUY":
                reasons.append(f"UI={ui_b}")
            if ema_bearish:
                reasons.append("8/20 EMA bearish")
            if sent_veto:
                reasons.append(f"sentiment={sentiment_score:.2f}")
            return {
                "final_rec": "🟡 WAIT (CONFLICT)",
                "final_bucket": "WATCH",
                "final_alloc": alloc,
                "reason": ", ".join(reasons) if reasons else "Conflict",
            }
        caps = [a for a in (sat_alloc, ui_alloc) if a is not None and a >= 0]
        final_alloc = round(min(caps), 2) if caps else 0.0
        return {
            "final_rec": "🟢 BUY",
            "final_bucket": "BUY",
            "final_alloc": final_alloc,
            "reason": "Aligned (Saturday + Live)",
        }
from google.api_core.exceptions import GoogleAPICallError
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
import pandas as pd
import yfinance as yf

SPREADSHEET_ID = os.environ["SHEETS_SPREADSHEET_ID"]
WATCHLIST_TAB = "Watchlist"
SIGNALS_TAB = "Signals_and_Actuals"

FALLBACK_TICKERS = [
    "AAPL", "GOOG", "AMZN", "TSM", "NVDA",
    "MU", "RKLB", "INTC", "CRWV", "SNDK",
]


def get_sheets_service():
    creds_info = json.loads(os.environ["GCP_SERVICE_ACCOUNT_JSON"])
    creds = Credentials.from_service_account_info(
        creds_info,
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    return build("sheets", "v4", credentials=creds).spreadsheets()


def load_watchlist(svc, tab: str = WATCHLIST_TAB) -> list[dict]:
    """Read Watchlist!A2:D. Columns: Ticker | Active | Max_Alloc_USD | Notes."""
    try:
        res = (
            svc.values()
            .get(spreadsheetId=SPREADSHEET_ID, range=f"{tab}!A2:D")
            .execute()
        )
    except Exception as exc:
        print(f"Warning: failed to read '{tab}' ({exc}); using fallback tickers.")
        return [{"ticker": t, "max_alloc": None, "notes": ""} for t in FALLBACK_TICKERS]

    rows = res.get("values", [])
    watchlist = []
    seen = set()

    for row in rows:
        if not row or not row[0].strip():
            continue
        ticker = row[0].strip().upper()
        if ticker in seen:
            continue

        active_raw = (
            row[1].strip().upper() if len(row) > 1 and row[1].strip() else "YES"
        )
        if active_raw not in ("YES", "TRUE", "1", "Y"):
            continue

        max_alloc = None
        if len(row) > 2 and row[2].strip():
            cleaned = row[2].strip().replace("$", "").replace(",", "")
            try:
                parsed = float(cleaned)
                if parsed > 0:
                    max_alloc = parsed
            except ValueError:
                max_alloc = None

        notes = row[3].strip() if len(row) > 3 and row[3].strip() else ""
        seen.add(ticker)
        watchlist.append({"ticker": ticker, "max_alloc": max_alloc, "notes": notes})

    if not watchlist:
        print(f"Warning: '{tab}' had no active rows; using fallback tickers.")
        return [{"ticker": t, "max_alloc": None, "notes": ""} for t in FALLBACK_TICKERS]

    return watchlist


def _suitability_key(
    signal: str,
    confidence: float,
    beta: float,
    entry_low: float | None,
    stop_loss: float | None,
):
    signal_rank = {"BUY": 0, "WATCH": 1, "SELL": 2}.get(signal, 3)
    broken_stop = (
        1
        if (entry_low is not None and stop_loss is not None and stop_loss >= entry_low)
        else 0
    )
    return (signal_rank, broken_stop, -confidence, abs(beta - 1.2))


def _resolve_rec_fn():
    """Load get_trading_recommendation from analysis_engine if present, else fallback."""
    import analysis_engine as ae

    if hasattr(ae, "get_trading_recommendation"):
        return ae.get_trading_recommendation

    def _fallback_rec(payload: dict, cfg: AnalyzerConfig) -> dict:
        rsi = float(payload.get("rsi", 50.0))
        ema_status = str(payload.get("ema_status", ""))
        price = float(payload.get("price", 0.0))
        atr_pct = float(payload.get("atr_pct", 3.0))
        conf = float(payload.get("market_confidence", 50.0))

        if ema_status == "Bullish Cross" and rsi >= 45:
            rec_text = "🟢 BUY"
            signal_type = "TREND"
        elif "AVOID" in str(payload.get("market_verdict", "")):
            rec_text = "🔴 AVOID"
            signal_type = "RISK"
        else:
            rec_text = "🟡 WAIT FOR BETTER ENTRY"
            signal_type = "TREND"

        band = max(price * (atr_pct / 100.0) * 0.5, 0.01)
        entry_low = round(price - band, 2)
        entry_high = round(price + band * 0.35, 2)
        stop_loss = round(entry_low * 0.92, 2)
        target_price = round(entry_high * 1.12, 2)
        alloc_usd = round(cfg.weekly_budget / max(cfg.max_positions_per_week, 1), 2)

        return {
            "recommendation": rec_text,
            "signal_type": signal_type,
            "entry_zone_low": entry_low,
            "entry_zone_high": entry_high,
            "target_price": target_price,
            "stop_loss": stop_loss,
            "alloc_usd": alloc_usd,
            "confidence": round(conf, 1),
        }

    return _fallback_rec


def build_rows(watchlist: list[dict], cfg: AnalyzerConfig) -> list[list]:
    now = datetime.now(timezone.utc)
    run_date = now.strftime("%Y-%m-%d")
    days_to_monday = (7 - now.weekday()) % 7 or 7
    week_of = (now + timedelta(days=days_to_monday)).strftime("%Y-%m-%d")

    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = (
        float(vix_hist["Close"].dropna().iloc[-1])
        if vix_hist is not None and not vix_hist.empty
        else 15.0
    )

    spy_hist = yf.Ticker("SPY").history(period="1y")
    spy_rets = (
        spy_hist["Close"].dropna().pct_change().dropna()
        if spy_hist is not None and not spy_hist.empty
        else pd.Series(dtype=float)
    )

    rec_fn = _resolve_rec_fn()
    candidates = []

    for item in watchlist:
        ticker = item["ticker"]
        result = analyze_ticker(ticker, cfg, rec_fn, spy_rets, vix)
        if not result:
            print(f"Skipping {ticker}: insufficient price history.")
            continue

        payload, rec = result
        sat_rec_text = str(rec.get("recommendation", ""))
        sat_bucket = str(rec.get("signal_bucket") or (
            "BUY" if "BUY" in sat_rec_text
            else ("SELL" if "AVOID" in sat_rec_text else "WATCH")
        ))
        sat_alloc = float(rec.get("alloc_usd", 0.0) or 0.0)
        gate_status = str(payload.get("gate_status") or rec.get("gate_status") or "PASS")

        gated = combine_two_keys(
            sat_bucket=sat_bucket,
            sat_rec=sat_rec_text,
            sat_alloc=sat_alloc,
            gate_status=gate_status,
            ui_rec=str(payload.get("ui_rec") or sat_rec_text),
            ui_bucket=str(payload.get("ui_bucket") or sat_bucket),
            ema_status=str(payload.get("ema_status") or ""),
            sentiment_score=payload.get("sentiment_score"),
            ui_alloc=payload.get("ui_alloc"),
            allow_conflict_half_size=False,
        )

        rec_text = gated["final_rec"]
        signal = gated["final_bucket"]
        gate_reason = gated["reason"]

        raw_alloc = float(gated["final_alloc"]) if signal == "BUY" else 0.0
        if signal == "BUY" and item["max_alloc"] is not None:
            raw_alloc = min(raw_alloc, item["max_alloc"])

        entry_low_raw = rec.get("entry_zone_low")
        stop_loss_raw = rec.get("stop_loss")
        entry_low = float(entry_low_raw) if entry_low_raw not in ("", None) else None
        stop_loss = float(stop_loss_raw) if stop_loss_raw not in ("", None) else None

        confidence = float(rec.get("confidence") or 0.0)
        beta = float(payload.get("beta") or 1.0)

        note_parts = [
            f"{rec_text} (conf {rec.get('confidence', 'n/a')}%, beta {beta})",
            f"Gate:{gate_reason}",
        ]
        if entry_low is not None and stop_loss is not None and stop_loss >= entry_low:
            note_parts.append("STOP_CHECK")
        earnings_info = payload.get("upcoming_earnings")
        if earnings_info:
            if isinstance(earnings_info, dict):
                ed_label = earnings_info.get("date") or f"in {earnings_info.get('days_until', '?')}d"
            else:
                ed_label = str(earnings_info)
            note_parts.append(f"EARNINGS:{ed_label}")
        if item["notes"]:
            note_parts.append(item["notes"])

        candidates.append(
            {
                "sort_key": _suitability_key(
                    signal, confidence, beta, entry_low, stop_loss
                ),
                "ticker": ticker,
                "signal": signal,
                "signal_type": rec.get("signal_type", ""),
                "entry_zone_low": rec.get("entry_zone_low", ""),
                "entry_zone_high": rec.get("entry_zone_high", ""),
                "target_price": rec.get("target_price", ""),
                "stop_loss": rec.get("stop_loss", ""),
                "raw_alloc": max(raw_alloc, 0.0),
                "note_parts": note_parts,
            }
        )

    candidates.sort(key=lambda c: c["sort_key"])

    remaining_budget = float(getattr(cfg, "weekly_budget", 1000.0) or 1000.0)
    max_positions = int(getattr(cfg, "max_positions_per_week", 2) or 2)
    funded_positions = 0

    rows = []
    for rank, c in enumerate(candidates, start=1):
        if (
            c["signal"] == "BUY"
            and remaining_budget > 0
            and funded_positions < max_positions
        ):
            alloc_usd = round(min(c["raw_alloc"], remaining_budget), 2)
            remaining_budget = round(remaining_budget - alloc_usd, 2)
            funded_positions += 1
        else:
            alloc_usd = 0.0

        notes = f"Rank #{rank} | " + " | ".join(c["note_parts"])
        rows.append(
            [
                run_date,
                week_of,
                c["ticker"],
                c["signal"],
                c["signal_type"],
                c["entry_zone_low"],
                c["entry_zone_high"],
                c["target_price"],
                c["stop_loss"],
                alloc_usd,
                "NO",          # Filled
                "",            # Actual_Entry
                "",            # Actual_Exit
                "Open",        # Exit_Reason
                "",            # Net_Pct
                "",            # Net_USD
                "NO",          # Alarm_Set
                notes,
            ]
        )

    return rows


def prepend_rows(svc, rows: list[list], tab: str = SIGNALS_TAB):
    if not rows:
        print("No rows generated; skipping sheet update.")
        return

    meta = svc.get(spreadsheetId=SPREADSHEET_ID).execute()
    sheet_id = next(
        s["properties"]["sheetId"]
        for s in meta.get("sheets", [])
        if s["properties"]["title"] == tab
    )

    try:
        svc.batchUpdate(
            spreadsheetId=SPREADSHEET_ID,
            body={
                "requests": [
                    {
                        "insertDimension": {
                            "range": {
                                "sheetId": sheet_id,
                                "dimension": "ROWS",
                                "startIndex": 1,
                                "endIndex": 1 + len(rows),
                            },
                            "inheritFromBefore": False,
                        }
                    }
                ]
            },
        ).execute()

        end_row = 1 + len(rows)
        svc.values().update(
            spreadsheetId=SPREADSHEET_ID,
            range=f"{tab}!A2:R{end_row}",
            valueInputOption="USER_ENTERED",
            body={"values": rows},
        ).execute()
    except GoogleAPICallError as exc:
        raise RuntimeError(f"Google Sheets update failed: {exc}") from exc

    print(f"Prepended {len(rows)} rows into {tab}!A2:R{1 + len(rows)}.")


def main():
    dry_run = os.environ.get("DRY_RUN", "").strip().lower() in ("1", "true", "yes")
    proxy_mode, _ = resolve_run_mode(sentiment_data=None, has_live_feeds=False)
    cfg = AnalyzerConfig(
        enable_bounce_buy=False,
        weekly_budget=1000.0,
        max_positions_per_week=2,
        proxy_mode=proxy_mode,
        require_exit_alarms=True,
    )

    svc = get_sheets_service()
    watchlist = load_watchlist(svc, WATCHLIST_TAB)
    print(f"Loaded {len(watchlist)} active tickers from {WATCHLIST_TAB}.")

    rows = build_rows(watchlist, cfg)
    if dry_run:
        total_alloc = sum(float(r[9] or 0.0) for r in rows)
        run_mode = "PROXY_MODE" if cfg.proxy_mode else "LIVE_CATALYSTS"
        print(
            f"DRY_RUN enabled [{run_mode}]: generated {len(rows)} rows (total Alloc_USD=${total_alloc:.2f})."
        )
        for r in rows[:5]:
            print(r)
        return

    prepend_rows(svc, rows, SIGNALS_TAB)


if __name__ == "__main__":
    main()
