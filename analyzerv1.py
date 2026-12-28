# analyzerv1.py — Streamlit UI & analysis helpers wired to analysis_engine.py
from __future__ import annotations

import os
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

from analysis_engine import (
    AnalyzerConfig,
    analyze_ticker,
    build_ticker_payload,
    combine_two_keys,
    fetch_options_metrics,
    fetch_upcoming_earnings_date,
    get_trading_recommendation,
    resolve_run_mode,
)


def load_saturday_signals_map(path: str = "signals/saturday_signals.tsv") -> dict[str, dict]:
    """Load latest Saturday signal rows keyed by uppercase ticker."""
    candidates = [path, "saturday_signals.tsv", "signals/saturday_signals.csv"]
    target = None
    for p in candidates:
        if os.path.exists(p):
            target = p
            break
    if not target:
        return {}

    sep = "\t" if target.endswith(".tsv") else ","
    try:
        df = pd.read_csv(target, sep=sep)
    except Exception:
        return {}
    if df is None or df.empty or "Ticker" not in df.columns:
        return {}

    out: dict[str, dict] = {}
    for _, row in df.iterrows():
        ticker = str(row.get("Ticker", "")).strip().upper()
        if not ticker:
            continue
        raw_alloc = str(row.get("Alloc_USD", row.get("Allocation", "0"))).replace("$", "").replace(",", "").strip()
        try:
            alloc_val = float(raw_alloc)
        except Exception:
            alloc_val = 0.0
        notes = str(row.get("Notes", "") or "")
        gate_status = "BELOW_200SMA" if "BELOW 200SMA" in notes.upper() else "PASS"
        out[ticker] = {
            "signal_bucket": str(row.get("Action", row.get("Signal_Bucket", "WATCH"))).strip().upper(),
            "recommendation": str(row.get("Recommendation", row.get("Action", "WATCH"))).strip(),
            "alloc_usd": alloc_val,
            "gate_status": gate_status,
            "notes": notes,
        }
    return out


def compute_final_decision_with_two_keys(
    ticker: str,
    payload: dict,
    decision: dict,
    sentiment_score: float | None = None,
    saturday_map: dict[str, dict] | None = None,
    allow_conflict_half_size: bool = False,
) -> dict:
    """Combine Saturday gatekeeper signal and live dashboard decision into one outcome."""
    sym = (ticker or "").strip().upper()
    sat_map = saturday_map if saturday_map is not None else load_saturday_signals_map()
    sat_row = sat_map.get(sym)

    if sat_row:
        sat_bucket = sat_row.get("signal_bucket", "WATCH")
        sat_rec = sat_row.get("recommendation", "WATCH")
        sat_alloc = float(sat_row.get("alloc_usd", 0.0) or 0.0)
        gate_status = payload.get("gate_status") or sat_row.get("gate_status", "PASS")
        sat_source = "SATURDAY_FILE"
    else:
        # Fallback if ticker isn't in Saturday output yet: still honor engine's gate_status
        gate_status = payload.get("gate_status", "PASS")
        sat_bucket = "WATCH" if gate_status == "BELOW_200SMA" else decision.get("signal_bucket", "WATCH")
        sat_rec = decision.get("recommendation", "WATCH")
        sat_alloc = 0.0 if gate_status == "BELOW_200SMA" else float(decision.get("alloc_usd", 0.0) or 0.0)
        sat_source = "ENGINE_FALLBACK"

    combined = combine_two_keys(
        sat_bucket=sat_bucket,
        sat_rec=sat_rec,
        sat_alloc=sat_alloc,
        gate_status=gate_status,
        ui_rec=decision.get("recommendation", ""),
        ui_bucket=decision.get("signal_bucket", "WATCH"),
        ema_status=payload.get("ema_status", ""),
        sentiment_score=sentiment_score,
        ui_alloc=float(decision.get("alloc_usd", 0.0) or 0.0),
        allow_conflict_half_size=allow_conflict_half_size,
    )

    display_alloc = combined["final_alloc"] if combined["final_bucket"] == "BUY" else 0.0
    spot = float(payload.get("price", 0.0) or 0.0)
    display_shares = int(display_alloc // spot) if (spot > 0 and display_alloc > 0) else 0

    return {
        **combined,
        "sat_source": sat_source,
        "sat_bucket": sat_bucket,
        "sat_rec": sat_rec,
        "sat_alloc": sat_alloc,
        "gate_status": gate_status,
        "display_alloc": display_alloc,
        "display_shares": display_shares,
    }


def run_ui_analysis(
    ticker: str,
    cfg: AnalyzerConfig,
    sentiment_score: float | None = None,
    saturday_path: str = "signals/saturday_signals.tsv",
) -> dict | None:
    """End-to-end UI helper returning payload, raw decision, and two-key combined result."""
    spy_hist = yf.Ticker("SPY").history(period="1y")
    spy_returns = spy_hist["Close"].pct_change().dropna() if (spy_hist is not None and not spy_hist.empty) else pd.Series(dtype=float)

    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = float(vix_hist["Close"].dropna().iloc[-1]) if (vix_hist is not None and not vix_hist.empty) else 15.0

    analyzed = analyze_ticker(ticker, cfg, get_trading_recommendation, spy_returns, vix)
    if not analyzed:
        return None
    payload, decision = analyzed
    sat_map = load_saturday_signals_map(saturday_path)
    combined = compute_final_decision_with_two_keys(
        ticker=ticker,
        payload=payload,
        decision=decision,
        sentiment_score=sentiment_score,
        saturday_map=sat_map,
    )
    return {
        "ticker": ticker.upper(),
        "timestamp": datetime.utcnow().isoformat(),
        "payload": payload,
        "decision": decision,
        "combined": combined,
    }
