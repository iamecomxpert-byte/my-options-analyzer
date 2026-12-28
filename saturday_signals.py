# saturday_signals.py — Weekly Saturday signal generator with 200-SMA gate & two-key combiner
from __future__ import annotations

import os
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf

from analysis_engine import (
    AnalyzerConfig,
    analyze_ticker,
    combine_two_keys,
    get_trading_recommendation,
    resolve_run_mode,
)

try:
    from trend_gates import apply_trend_gates
except Exception:
    apply_trend_gates = None

DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
    "AMD", "AVGO", "CRM", "HOOD", "BKNG", "KTOS", "SNDK", "CRWV",
]


def _load_watchlist() -> list[str]:
    env_tickers = os.getenv("WATCHLIST_TICKERS", "").strip()
    if env_tickers:
        return [t.strip().upper() for t in env_tickers.split(",") if t.strip()]
    for path in ("watchlist.txt", "tickers.txt"):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                items = [line.strip().upper() for line in f if line.strip() and not line.startswith("#")]
            if items:
                return items
    return DEFAULT_TICKERS


def _get_market_context() -> tuple[pd.Series, float]:
    spy_hist = yf.Ticker("SPY").history(period="1y")
    spy_returns = (
        spy_hist["Close"].pct_change().dropna()
        if (spy_hist is not None and not spy_hist.empty)
        else pd.Series(dtype=float)
    )
    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = (
        float(vix_hist["Close"].dropna().iloc[-1])
        if (vix_hist is not None and not vix_hist.empty)
        else 15.0
    )
    return spy_returns, vix


def generate_saturday_signals(
    tickers: list[str] | None = None,
    cfg: AnalyzerConfig | None = None,
    output_path: str = "signals/saturday_signals.tsv",
) -> pd.DataFrame:
    cfg = cfg or AnalyzerConfig(
        weekly_budget=float(os.getenv("WEEKLY_BUDGET", "1000.0")),
        max_positions_per_week=int(os.getenv("MAX_POSITIONS_PER_WEEK", "2")),
        proxy_mode=True,
        require_exit_alarms=True,
    )
    proxy_mode, run_mode_label = resolve_run_mode(sentiment_data=None, has_live_feeds=False)
    cfg.proxy_mode = proxy_mode

    watchlist = tickers or _load_watchlist()
    spy_returns, vix = _get_market_context()

    today = datetime.now().date()
    week_start = today.isoformat()
    week_end = (today + timedelta(days=7)).isoformat()

    rows: list[dict] = []
    for ticker in watchlist:
        analyzed = analyze_ticker(ticker, cfg, get_trading_recommendation, spy_returns, vix)
        if not analyzed:
            continue
        payload, rec = analyzed

        if apply_trend_gates is not None:
            try:
                payload = apply_trend_gates(ticker, payload)
                # Re-run recommendation only if gate_status changed to BELOW_200SMA or WAIT_FOR_CONFIRMATION
                if payload.get("gate_status") in ("BELOW_200SMA", "WAIT_FOR_CONFIRMATION"):
                    rec = get_trading_recommendation(payload, cfg)
            except Exception:
                pass

        gate_status = payload.get("gate_status", "PASS")
        sat_bucket = rec.get("signal_bucket", "WATCH")
        sat_rec = rec.get("recommendation", "WATCH")
        sat_alloc = float(rec.get("alloc_usd", 0.0) or 0.0)

        combined = combine_two_keys(
            sat_bucket=sat_bucket,
            sat_rec=sat_rec,
            sat_alloc=sat_alloc,
            gate_status=gate_status,
            ui_rec=sat_rec,
            ui_bucket=sat_bucket,
            ema_status=payload.get("ema_status", ""),
            sentiment_score=None,
            ui_alloc=sat_alloc,
        )

        final_bucket = combined["final_bucket"]
        final_rec = combined["final_rec"]
        final_alloc = combined["final_alloc"]

        earnings_date = rec.get("earnings_date") or ""
        beta_val = payload.get("beta", 1.0)
        conf_val = rec.get("confidence", 50)
        notes = (
            f"{final_rec} (conf {conf_val}%, beta {beta_val:.2f}) | "
            f"GATE:{gate_status} | MODE:{run_mode_label}"
            + (f" | EARNINGS:{earnings_date}" if earnings_date else "")
        )

        rows.append({
            "Week_Start": week_start,
            "Week_End": week_end,
            "Ticker": ticker,
            "Action": final_bucket,
            "Signal_Type": rec.get("signal_type", "TREND"),
            "Entry_Low": f"${rec.get('entry_zone_low', 0.0):.2f}",
            "Entry_High": f"${rec.get('entry_zone_high', 0.0):.2f}",
            "Target": f"${rec.get('target_price', 0.0):.2f}",
            "Stop_Loss": f"${rec.get('stop_loss', 0.0):.2f}",
            "Alloc_USD": f"${final_alloc:.2f}",
            "Alarm_Set": "NO",
            "Fill_Price": "",
            "Exit_Price": "",
            "Status": "Open",
            "PnL_USD": "",
            "Executed": "NO",
            "Notes": notes,
            "_rank_score": (
                (1000.0 if final_bucket == "BUY" else (100.0 if final_bucket == "WATCH" else 0.0))
                + float(rec.get("net_score", 0.0) or 0.0)
            ),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="_rank_score", ascending=False).reset_index(drop=True)
        for idx in range(len(df)):
            df.loc[idx, "Notes"] = f"Rank #{idx + 1} | " + df.loc[idx, "Notes"]
        df = df.drop(columns=["_rank_score"])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, sep="\t", index=False)
    return df


if __name__ == "__main__":
    out_df = generate_saturday_signals()
    print(f"Generated {len(out_df)} Saturday signals.")
