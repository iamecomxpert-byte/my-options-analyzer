import ast
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

from google.api_core.exceptions import GoogleAPICallError
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
import numpy as np
import pandas as pd
import yfinance as yf

SPREADSHEET_ID = os.environ["SHEETS_SPREADSHEET_ID"]
WATCHLIST_TAB = "Watchlist"
SIGNALS_TAB = "Signals_and_Actuals"

FALLBACK_TICKERS = [
    "AAPL", "GOOG", "AMZN", "TSM", "NVDA",
    "MU", "RKLB", "INTC", "CRWV", "SNDK",
]

ENGINE_CANDIDATES = [
    "analyzerv1.py",
    "analyzerv1 (4).py",
]


def get_sheets_service():
    creds_info = json.loads(os.environ["GCP_SERVICE_ACCOUNT_JSON"])
    creds = Credentials.from_service_account_info(
        creds_info,
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    return build("sheets", "v4", credentials=creds).spreadsheets()


def resolve_engine_path(explicit_path: str | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
    for candidate in ENGINE_CANDIDATES:
        p = Path(candidate)
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find analyzer script. Checked: {', '.join(ENGINE_CANDIDATES)}"
    )


def load_engine(path: str | None = None):
    engine_path = resolve_engine_path(path)
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.ClassDef) and node.name == "AnalyzerConfig")
        or (
            isinstance(node, ast.FunctionDef)
            and node.name == "get_trading_recommendation"
        )
    ]
    if len(nodes) < 2:
        raise RuntimeError(
            f"Expected AnalyzerConfig and get_trading_recommendation in {engine_path}"
        )
    namespace = {"dataclass": dataclass}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(engine_path), "exec"),
        namespace,
    )
    return namespace["AnalyzerConfig"], namespace["get_trading_recommendation"]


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


def fetch_metrics(ticker: str, spy_returns: pd.Series) -> dict | None:
    hist = yf.Ticker(ticker).history(period="1y")
    if hist is None or hist.empty or len(hist) < 30:
        print(f"Skipping {ticker}: insufficient price history.")
        return None

    close = hist["Close"].dropna()
    if len(close) < 30:
        return None

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + gain / loss))
    rsi = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0

    ema8 = close.ewm(span=8, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    lower = sma20 - 2 * std20
    upper = sma20 + 2 * std20
    band_width = max(float(upper.iloc[-1] - lower.iloc[-1]), 1e-6)
    bb_pos = float(np.clip((close.iloc[-1] - lower.iloc[-1]) / band_width * 100, 0, 100))

    tr = pd.concat(
        [
            hist["High"] - hist["Low"],
            (hist["High"] - hist["Close"].shift(1)).abs(),
            (hist["Low"] - hist["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_pct = float((tr.rolling(14).mean().iloc[-1] / close.iloc[-1]) * 100)

    rets = close.pct_change().dropna()
    aligned = pd.concat([rets, spy_returns], axis=1, join="inner").dropna()
    if len(aligned) >= 30 and aligned.iloc[:, 1].var() > 0:
        beta = float(
            np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
            / aligned.iloc[:, 1].var()
        )
    else:
        beta = 1.0

    ema_status = (
        "Bullish Cross" if ema8.iloc[-1] > ema20.iloc[-1] else "Bearish Separation"
    )

    return {
        "price": round(float(close.iloc[-1]), 2),
        "rsi": round(rsi, 2),
        "ema_status": ema_status,
        "bollinger_pos": round(bb_pos, 2),
        "atr_pct": round(atr_pct, 2),
        "beta": round(beta, 2),
    }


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


def build_rows(watchlist: list[dict], cfg, rec_fn) -> list[list]:
    now = datetime.now(timezone.utc)
    run_date = now.strftime("%Y-%m-%d")
    days_to_monday = (7 - now.weekday()) % 7 or 7
    week_of = (now + timedelta(days=days_to_monday)).strftime("%Y-%m-%d")

    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = float(vix_hist["Close"].dropna().iloc[-1]) if not vix_hist.empty else 15.0

    spy_hist = yf.Ticker("SPY").history(period="1y")
    spy_rets = (
        spy_hist["Close"].dropna().pct_change().dropna()
        if not spy_hist.empty
        else pd.Series(dtype=float)
    )

    candidates = []
    for item in watchlist:
        ticker = item["ticker"]
        metrics = fetch_metrics(ticker, spy_rets)
        if not metrics:
            continue

        payload = {
            **metrics,
            "iv_hv_spread": 0.0,
            "pcr": 0.85,
            "market_verdict": "✅ BUY" if metrics["rsi"] >= 40 else "⏳ WAIT",
            "market_confidence": 70.0 if metrics["rsi"] >= 40 else 55.0,
            "vix": round(vix, 2),
            "economic_events": [],
            "upcoming_earnings": None,
        }
        rec = rec_fn(payload, cfg)

        rec_text = str(rec.get("recommendation", ""))
        if "BUY" in rec_text:
            signal = "BUY"
        elif "AVOID" in rec_text:
            signal = "SELL"
        else:
            signal = "WATCH"

        raw_alloc = float(rec.get("alloc_usd", 0.0) or 0.0)
        if item["max_alloc"] is not None:
            raw_alloc = min(raw_alloc, item["max_alloc"])

        entry_low_raw = rec.get("entry_zone_low")
        stop_loss_raw = rec.get("stop_loss")
        entry_low = float(entry_low_raw) if entry_low_raw not in ("", None) else None
        stop_loss = float(stop_loss_raw) if stop_loss_raw not in ("", None) else None

        confidence = float(rec.get("confidence") or 0.0)
        beta = float(metrics.get("beta") or 1.0)

        note_parts = [
            f"{rec_text} (conf {rec.get('confidence', 'n/a')}%, beta {metrics['beta']})"
        ]
        if entry_low is not None and stop_loss is not None and stop_loss >= entry_low:
            note_parts.append("STOP_CHECK")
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
    AnalyzerConfig, get_trading_recommendation = load_engine()

    cfg = AnalyzerConfig(
        enable_bounce_buy=False,
        weekly_budget=1000.0,
        max_positions_per_week=2,
        proxy_mode=True,
        require_exit_alarms=True,
    )

    svc = get_sheets_service()
    watchlist = load_watchlist(svc, WATCHLIST_TAB)
    print(f"Loaded {len(watchlist)} active tickers from {WATCHLIST_TAB}.")

    rows = build_rows(watchlist, cfg, get_trading_recommendation)
    if dry_run:
        total_alloc = sum(float(r[9] or 0.0) for r in rows)
        print(
            f"DRY_RUN enabled: generated {len(rows)} rows (total Alloc_USD=${total_alloc:.2f})."
        )
        for r in rows[:5]:
            print(r)
        return

    prepend_rows(svc, rows, SIGNALS_TAB)


if __name__ == "__main__":
    main()
