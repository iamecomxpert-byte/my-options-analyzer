# analysis_engine.py — Single source of truth for both Streamlit UI and Saturday cron
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class AnalyzerConfig:
    enable_bounce_buy: bool = False
    bounce_rsi_max: float = 35.0
    bounce_bb_max: float = 35.0
    bounce_alt_rsi_max: float = 38.0
    bounce_alt_bb_max: float = 25.0
    bounce_target_mult: float = 0.75
    bounce_size_mult: float = 0.50
    weekly_budget: float = 1000.0
    max_positions_per_week: int = 2
    proxy_mode: bool = True
    require_exit_alarms: bool = True


def fetch_upcoming_earnings_date(ticker: str) -> str | None:
    """Return ISO date string of next earnings report if available."""
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, list) and ed:
                return str(ed[0])[:10]
            if ed:
                return str(ed)[:10]
    except Exception:
        pass
    return None


def fetch_options_metrics(ticker: str, spot_price: float) -> dict:
    """Compute real ATM IV, PCR (put/call volume or OI), and IV-HV spread fallback."""
    t = yf.Ticker(ticker)
    try:
        exps = t.options
        if not exps:
            return {"pcr": 0.85, "iv_hv_spread": 0.0, "atm_iv": None}
        chain = t.option_chain(exps[0])
        calls, puts = chain.calls, chain.puts

        call_vol = float(calls["volume"].fillna(0).sum())
        put_vol = float(puts["volume"].fillna(0).sum())
        if call_vol > 0:
            pcr = round(put_vol / call_vol, 2)
        else:
            call_oi = float(calls["openInterest"].fillna(0).sum())
            put_oi = float(puts["openInterest"].fillna(0).sum())
            pcr = round(put_oi / call_oi, 2) if call_oi > 0 else 0.85

        atm_row = calls.iloc[(calls["strike"] - spot_price).abs().argsort()[:1]]
        atm_iv = (
            float(atm_row["impliedVolatility"].iloc[0])
            if not atm_row.empty and pd.notna(atm_row["impliedVolatility"].iloc[0])
            else None
        )
        return {"pcr": pcr, "iv_hv_spread": 0.0, "atm_iv": atm_iv}
    except Exception:
        return {"pcr": 0.85, "iv_hv_spread": 0.0, "atm_iv": None}


def build_ticker_payload(ticker: str, spy_returns: pd.Series, vix: float) -> dict | None:
    """Shared feature builder used identically by both the UI and Saturday job."""
    hist = yf.Ticker(ticker).history(period="1y")
    if hist is None or hist.empty or len(hist) < 30:
        return None

    close = hist["Close"].dropna()
    if len(close) < 30:
        return None
    price = float(close.iloc[-1])

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + gain / loss))
    rsi = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0

    # EMAs & Bollinger Bands
    ema8 = close.ewm(span=8, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    lower, upper = sma20 - 2 * std20, sma20 + 2 * std20
    bb_pos = float(np.clip((price - lower.iloc[-1]) / max(float(upper.iloc[-1] - lower.iloc[-1]), 1e-6) * 100, 0, 100))

    # ATR% & HV(20)
    tr = pd.concat(
        [
            hist["High"] - hist["Low"],
            (hist["High"] - hist["Close"].shift(1)).abs(),
            (hist["Low"] - hist["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_pct = float((tr.rolling(14).mean().iloc[-1] / price) * 100)
    rets = close.pct_change().dropna()
    hv20 = float(rets.tail(20).std() * np.sqrt(252)) if len(rets) >= 20 else 0.0

    # Beta vs SPY
    aligned = pd.concat([rets, spy_returns], axis=1, join="inner").dropna()
    beta = (
        float(np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1] / aligned.iloc[:, 1].var())
        if len(aligned) >= 30 and aligned.iloc[:, 1].var() > 0
        else 1.0
    )

    ema_status = "Bullish Cross" if ema8.iloc[-1] > ema20.iloc[-1] else "Bearish Separation"
    opt = fetch_options_metrics(ticker, price)
    iv_hv_spread = round((opt["atm_iv"] - hv20) * 100, 2) if opt["atm_iv"] is not None else 0.0

    # Move your UI's real market_verdict / market_confidence logic here
    if ema_status == "Bullish Cross" and rsi >= 40:
        market_verdict, market_confidence = "✅ BUY", 70.0
    else:
        market_verdict, market_confidence = "⏳ WAIT", 55.0

    return {
        "price": round(price, 2),
        "rsi": round(rsi, 2),
        "ema_status": ema_status,
        "bollinger_pos": round(bb_pos, 2),
        "atr_pct": round(atr_pct, 2),
        "beta": round(beta, 2),
        "iv_hv_spread": iv_hv_spread,
        "pcr": opt["pcr"],
        "market_verdict": market_verdict,
        "market_confidence": market_confidence,
        "vix": round(vix, 2),
        "economic_events": [],  # Plug in your UI's macro-calendar helper here
        "upcoming_earnings": fetch_upcoming_earnings_date(ticker),
    }


def analyze_ticker(ticker: str, cfg: AnalyzerConfig, rec_fn, spy_returns: pd.Series, vix: float):
    payload = build_ticker_payload(ticker, spy_returns, vix)
    if not payload:
        return None
    rec = rec_fn(payload, cfg)
    return payload, rec
