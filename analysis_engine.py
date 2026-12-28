# analysis_engine.py — Single source of truth for UI, Daily Tracker, and Saturday Signals
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from zoneinfo import ZoneInfo
import json
import os
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf

NEW_YORK = ZoneInfo("America/New_York")
MARKET_CLOSE = dt_time(16, 0)
DECISION_EXPIRY_DAYS = 90       # every decision uses the option expiry nearest to this
NEAR_HIGH_PCT = -3.0            # "near the 52-week high" = within 3%
MIN_VOLUME_RATIO = 1.15         # volume needed to confirm a move near the high
NEWS_VETO_SCORE = -0.5          # news sentiment at or below this blocks a BUY
PRACTICE_SETUPS = ()            # setups listed here ("TREND", "DIP") are shown as $0 practice trades
EXIT_ATR = 3.0                  # stop and target: this many typical days' moves (ATR) from entry
MAX_HOLD_DAYS = 40              # close a trade still open after this many trading days
EARNINGS_BLOCK_DAYS = 7         # no new BUY when earnings are this close (not tested on past prices)
BLOCK_UNKNOWN_EARNINGS = True   # no BUY when the earnings date can't be found; False = BUY with a warning
RETRY_SECONDS = 2               # wait before asking Yahoo a second time
BUY_WIN_RATE = 56               # % of past trades that won under this rule, large companies 2016-2026


@dataclass
class AnalyzerConfig:
    weekly_budget: float = 500.0
    max_positions_per_week: int = 2
    proxy_mode: bool = True
    require_exit_alarms: bool = True


def resolve_run_mode(sentiment_data: dict | None = None, has_live_feeds: bool = False) -> tuple[bool, str]:
    """Single run-mode resolver shared by UI, Daily Tracker, and Saturday job."""
    proxy_mode = not bool(has_live_feeds and sentiment_data is not None)
    label = "PROXY_MODE" if proxy_mode else "LIVE_CATALYSTS"
    return proxy_mode, label


def fetch_upcoming_earnings_date(ticker: str) -> dict | None:
    """Return the earnings date and days_until, trying twice, or None when it can't be found."""
    found = _read_earnings_date(ticker)
    if found is None:
        time.sleep(RETRY_SECONDS)
        found = _read_earnings_date(ticker)
    return found


def _read_earnings_date(ticker: str) -> dict | None:
    t = yf.Ticker(ticker)
    earnings_date = None

    try:
        cal = t.calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, list) and ed:
                earnings_date = ed[0]
            elif ed:
                earnings_date = ed
        elif hasattr(cal, "empty") and not cal.empty and "Earnings Date" in getattr(cal, "index", []):
            ed = cal.loc["Earnings Date"]
            if isinstance(ed, pd.Series):
                ed = ed.iloc[0]
            earnings_date = ed
    except Exception:
        earnings_date = None

    if earnings_date is None:
        try:
            ed_df = t.get_earnings_dates(limit=8)
            if ed_df is not None and not ed_df.empty:
                today_ts = pd.Timestamp(datetime.now().date())
                idx = pd.to_datetime(ed_df.index).tz_localize(None)
                future = [d for d in idx if d >= today_ts]
                if future:
                    earnings_date = min(future)
        except Exception:
            earnings_date = None

    if earnings_date is not None:
        try:
            parsed = pd.to_datetime(earnings_date).tz_localize(None).date()
            days_until = (parsed - datetime.now().date()).days
            return {"date": parsed.isoformat(), "days_until": days_until}
        except Exception:
            return None
    return None


def pick_decision_expiry(expiries, today: date | None = None) -> str | None:
    """Return the expiry closest to 90 days away, so every report reads the same options."""
    if not expiries:
        return None
    today = today or datetime.now().date()
    return min(expiries, key=lambda e: abs((pd.to_datetime(e).date() - today).days - DECISION_EXPIRY_DAYS))


def completed_volume_ratio(hist: pd.DataFrame, now: datetime | None = None) -> float | None:
    """Last completed day's volume divided by the average of the last 20 completed days.

    While the New York market is still open, today's bar only holds part of a day's
    trading, so it is left out.
    """
    if hist is None or hist.empty or "Volume" not in hist:
        return None
    now_ny = (now or datetime.now(NEW_YORK)).astimezone(NEW_YORK)
    volume = hist["Volume"]
    if hist.index[-1].date() >= now_ny.date() and now_ny.time() < MARKET_CLOSE:
        volume = volume.iloc[:-1]
    volume = volume.dropna()
    if volume.empty:
        return None
    avg_20 = float(volume.tail(20).mean())
    return round(float(volume.iloc[-1]) / avg_20, 2) if avg_20 > 0 else None


def fetch_market_context() -> tuple[pd.Series, float]:
    """SPY daily returns and the latest VIX, shared by the dashboard and both emails."""
    spy_hist = yf.Ticker("SPY").history(period="1y")
    spy_returns = (
        spy_hist["Close"].pct_change().dropna()
        if (spy_hist is not None and not spy_hist.empty and "Close" in spy_hist)
        else pd.Series(dtype=float)
    )
    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix_close = (
        vix_hist["Close"].dropna()
        if (vix_hist is not None and not vix_hist.empty and "Close" in vix_hist)
        else pd.Series(dtype=float)
    )
    return spy_returns, (float(vix_close.iloc[-1]) if not vix_close.empty else 18.0)


def fetch_options_metrics(ticker: str, spot_price: float, hv20_pct: float = 0.0, expiry: str | None = None) -> dict:
    """Single source for PCR, ATM IV, and IV/HV spread across UI and headless jobs.

    Tries twice. When both fail it returns neutral stand-in values with options_loaded False.
    """
    metrics = _read_options_metrics(ticker, spot_price, hv20_pct, expiry)
    if not metrics["options_loaded"]:
        time.sleep(RETRY_SECONDS)
        metrics = _read_options_metrics(ticker, spot_price, hv20_pct, expiry)
    return metrics


def _read_options_metrics(ticker: str, spot_price: float, hv20_pct: float, expiry: str | None) -> dict:
    stand_in = {"pcr": 0.85, "iv_hv_spread": 0.0, "atm_iv": None, "skew_pct": 0.0, "options_loaded": False}
    t = yf.Ticker(ticker)
    try:
        exps = t.options
        if not exps:
            return stand_in
        target_expiry = expiry if (expiry and expiry in exps) else pick_decision_expiry(exps)
        chain = t.option_chain(target_expiry)
        calls, puts = chain.calls, chain.puts

        call_vol = float(calls["volume"].fillna(0).sum()) if "volume" in calls.columns else 0.0
        put_vol = float(puts["volume"].fillna(0).sum()) if "volume" in puts.columns else 0.0
        if call_vol > 0:
            pcr = round(put_vol / call_vol, 2)
        else:
            call_oi = float(calls["openInterest"].fillna(0).sum()) if "openInterest" in calls.columns else 0.0
            put_oi = float(puts["openInterest"].fillna(0).sum()) if "openInterest" in puts.columns else 0.0
            pcr = round(put_oi / call_oi, 2) if call_oi > 0 else 0.85

        atm_call = calls.iloc[(calls["strike"] - spot_price).abs().argsort()[:1]]
        atm_put = puts.iloc[(puts["strike"] - spot_price).abs().argsort()[:1]] if not puts.empty else pd.DataFrame()
        atm_iv = (
            float(atm_call["impliedVolatility"].iloc[0])
            if not atm_call.empty and pd.notna(atm_call["impliedVolatility"].iloc[0])
            else None
        )
        put_iv = (
            float(atm_put["impliedVolatility"].iloc[0])
            if not atm_put.empty and "impliedVolatility" in atm_put.columns and pd.notna(atm_put["impliedVolatility"].iloc[0])
            else atm_iv
        )
        skew_pct = round((put_iv - atm_iv) * 100.0, 1) if (put_iv is not None and atm_iv is not None) else 0.0
        iv_hv_spread = round((atm_iv * 100.0) - hv20_pct, 2) if atm_iv is not None else 0.0
        return {"pcr": pcr, "iv_hv_spread": iv_hv_spread, "atm_iv": atm_iv, "skew_pct": skew_pct, "options_loaded": True}
    except Exception:
        return stand_in


def fetch_headless_sentiment(ticker: str) -> tuple[dict | None, bool]:
    """
    Optional CI/headless live-catalyst sentiment fetcher using FINNHUB_API_KEY and GROQ_API_KEY.
    Fail-closed: returns (None, False) if keys are missing or any call fails.
    """
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not finnhub_key or not groq_key:
        return None, False

    try:
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=7)
        resp = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={
                "symbol": ticker,
                "from": start_date.strftime("%Y-%m-%d"),
                "to": end_date.strftime("%Y-%m-%d"),
                "token": finnhub_key,
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return None, False
        articles = resp.json() or []
        if not articles:
            return None, False

        headlines = "\n".join(
            f"- {a.get('headline', '')}: {str(a.get('summary', ''))[:160]}"
            for a in articles[:6]
        )
        prompt = (
            f"Analyze recent news for {ticker} and return ONLY JSON with keys "
            f"sentiment_score (float -1.0 to 1.0), sentiment_label (Bullish/Neutral/Bearish).\n{headlines}"
        )
        g_resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {groq_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 200,
            },
            timeout=15,
        )
        if g_resp.status_code != 200:
            return None, False
        content = g_resp.json()["choices"][0]["message"]["content"]
        s_idx, e_idx = content.find("{"), content.rfind("}") + 1
        if s_idx == -1 or e_idx <= s_idx:
            return None, False
        parsed = json.loads(content[s_idx:e_idx])
        score = float(parsed.get("sentiment_score", 0.0))
        score = max(-1.0, min(1.0, score))
        return {
            "sentiment_score": score,
            "sentiment_label": str(parsed.get("sentiment_label", "Neutral")),
        }, True
    except Exception:
        return None, False


def calculate_weighted_verdict(
    vix: float,
    rsi: float,
    iv_hv_spread: float,
    sentiment_score: float,
    skew: float,
    beta: float,
) -> tuple[str, float]:
    """Shared PhD weighted verdict scorer used by both UI and headless Key 2 evaluation."""
    if 12 <= vix <= 25:
        vix_score = 100.0
    elif vix < 12:
        vix_score = 50.0
    else:
        vix_score = max(0.0, 100.0 - (vix - 25.0) * 4.0)

    if 30 <= rsi <= 70:
        rsi_score = 100.0
    elif rsi > 70:
        rsi_score = max(0.0, 100.0 - (rsi - 70.0) * 3.0)
    else:
        rsi_score = max(0.0, 100.0 - (30.0 - rsi) * 3.0)

    if -10 <= iv_hv_spread <= 10:
        spread_score = 100.0
    elif iv_hv_spread > 20:
        spread_score = 0.0
    elif iv_hv_spread < -20:
        spread_score = 50.0
    else:
        spread_score = 100.0 - abs(iv_hv_spread) * 2.0

    sentiment_norm = max(0.0, min(100.0, (sentiment_score + 1.0) * 50.0))

    if skew > 0:
        skew_score = 100.0
    elif skew == 0:
        skew_score = 60.0
    else:
        skew_score = 20.0

    if 0.8 <= beta <= 1.2:
        beta_score = 100.0
    elif 1.2 < beta <= 1.5:
        beta_score = 70.0
    elif beta < 0.8:
        beta_score = 80.0
    else:
        beta_score = 40.0

    confidence = round(
        vix_score * 0.20
        + rsi_score * 0.15
        + spread_score * 0.20
        + sentiment_norm * 0.20
        + skew_score * 0.15
        + beta_score * 0.10,
        1,
    )
    if confidence >= 65:
        return "✅ BUY", confidence
    if confidence >= 40:
        return "⏳ WAIT", confidence
    return "❌ DROP", confidence


def market_is_up(spy_returns: pd.Series) -> bool | None:
    """Is the S&P 500 fund (SPY) above its 200-day average? None when there is too little data."""
    if spy_returns is None or len(spy_returns) < 200:
        return None
    level = (1 + spy_returns).cumprod()
    return bool(level.iloc[-1] > level.tail(200).mean())


def build_ticker_payload(
    ticker: str,
    spy_returns: pd.Series,
    vix: float,
    sentiment_data: dict | None = None,
    has_live_feeds: bool = False,
) -> dict | None:
    """Shared feature builder used identically by UI and headless scripts."""
    hist = yf.Ticker(ticker).history(period="1y")
    if hist is None or hist.empty or len(hist) < 30:
        return None

    hist = hist.dropna(subset=["Close"])
    close = hist["Close"]
    if len(close) < 30:
        return None
    price = float(close.iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + gain / loss))
    rsi = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0

    ema8 = close.ewm(span=8, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    lower, upper = sma20 - 2 * std20, sma20 + 2 * std20
    bb_pos = float(
        np.clip(
            (price - lower.iloc[-1]) / max(float(upper.iloc[-1] - lower.iloc[-1]), 1e-6) * 100,
            0,
            100,
        )
    )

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
    hv20_pct = float(rets.tail(20).std() * np.sqrt(252) * 100) if len(rets) >= 20 else 0.0

    aligned = pd.concat([rets, spy_returns], axis=1, join="inner").dropna()
    beta = (
        float(np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1] / aligned.iloc[:, 1].var())
        if len(aligned) >= 30 and aligned.iloc[:, 1].var() > 0
        else 1.0
    )

    ema_status = "Bullish Cross" if ema8.iloc[-1] > ema20.iloc[-1] else "Bearish Separation"

    sma_200 = float(close.rolling(200, min_periods=200).mean().iloc[-1]) if len(close) >= 200 else None
    above_sma_200 = (price > sma_200) if sma_200 is not None else None
    dist_sma_200_pct = round(((price - sma_200) / sma_200) * 100.0, 2) if sma_200 else None
    high_52w = float(hist["High"].tail(252).max()) if "High" in hist else price
    dist_high_52w_pct = round(((price - high_52w) / high_52w) * 100.0, 2) if high_52w else None
    vol_ratio_20d = completed_volume_ratio(hist)
    extended_no_vol_confirm = bool(
        above_sma_200
        and dist_high_52w_pct is not None and dist_high_52w_pct >= NEAR_HIGH_PCT
        and (vol_ratio_20d is None or vol_ratio_20d < MIN_VOLUME_RATIO)
    )
    if above_sma_200 is False:
        gate_status = "BELOW_200SMA"
    elif sma_200 is None:
        gate_status = "INSUFFICIENT_DATA"
    elif extended_no_vol_confirm:
        gate_status = "WAIT_FOR_CONFIRMATION"
    else:
        gate_status = "PASS"

    opt = fetch_options_metrics(ticker, price, hv20_pct=hv20_pct) or {}
    atm_iv = opt.get("atm_iv")
    iv_hv_spread = (
        opt["iv_hv_spread"]
        if opt.get("iv_hv_spread") is not None
        else (round((atm_iv * 100.0) - hv20_pct, 2) if atm_iv is not None else 0.0)
    )
    skew_pct = float(opt.get("skew_pct", 0.0) or 0.0)

    sentiment_score = (
        float(sentiment_data["sentiment_score"])
        if (has_live_feeds and isinstance(sentiment_data, dict) and sentiment_data.get("sentiment_score") is not None)
        else None
    )
    # News is a veto only (see get_trading_recommendation). It is left out of the score so
    # that the dashboard and the emails reach the same score for the same stock.
    weighted_verdict, weighted_confidence = calculate_weighted_verdict(
        vix=vix,
        rsi=rsi,
        iv_hv_spread=iv_hv_spread,
        sentiment_score=0.0,
        skew=skew_pct,
        beta=beta,
    )

    return {
        "price": round(price, 2),
        "rsi": round(rsi, 2),
        "ema_status": ema_status,
        "ema20": round(float(ema20.iloc[-1]), 2),
        "bollinger_pos": round(bb_pos, 2),
        "atr_pct": round(atr_pct, 2),
        "beta": round(beta, 2),
        "iv_hv_spread": iv_hv_spread,
        "skew_pct": skew_pct,
        "pcr": opt["pcr"],
        "options_loaded": opt.get("options_loaded", True),
        "market_verdict": weighted_verdict,
        "market_confidence": weighted_confidence,
        "sentiment_score": sentiment_score,
        "vix": round(vix, 2),
        "economic_events": [],
        "upcoming_earnings": fetch_upcoming_earnings_date(ticker),
        "sma_200": round(sma_200, 2) if sma_200 is not None else None,
        "above_sma_200": above_sma_200,
        "market_up": market_is_up(spy_returns),
        "dist_sma_200_pct": dist_sma_200_pct,
        "vol_ratio_20d": vol_ratio_20d,
        "extended_no_vol_confirm": extended_no_vol_confirm,
        "gate_status": gate_status,
    }


def get_trading_recommendation(data: dict, cfg: AnalyzerConfig = AnalyzerConfig()) -> dict:
    """Shared contextual trading recommendation engine for UI and headless scripts."""
    vix = data.get("vix", 15)

    if vix < 12:
        regime_desc = "Low Volatility - Options cheap, but low premiums"
    elif vix < 20:
        regime_desc = "Optimal - Normal volatility regime"
    elif vix < 25:
        regime_desc = "Elevated Volatility - Options expensive, higher gamma potential"
    else:
        regime_desc = "High Volatility - Options overpriced, caution advised"

    rsi = data.get("rsi", 50)
    ema_status = data.get("ema_status", "neutral")
    bollinger_pos = data.get("bollinger_pos", 50)
    iv_hv_spread = data.get("iv_hv_spread", 0)
    beta = data.get("beta", 1.0)
    pcr = data.get("pcr", 0.5)
    market_verdict = data.get("market_verdict", "")
    market_confidence = data.get("market_confidence", 0)
    price = data.get("price", 100)
    atr_pct = data.get("atr_pct", 3.0)
    above_sma_200 = data.get("above_sma_200", None)
    market_up = data.get("market_up", None)
    sma_200 = data.get("sma_200", None)

    events = data.get("economic_events", [])
    event_impact_score = 0.0
    high_impact_events_coming = 0
    event_details = []

    if events:
        for event in events:
            days_until = event.get("days_until", 99)
            impact = event.get("impact", "Low")
            if 0 <= days_until <= 10:
                if impact == "High":
                    high_impact_events_coming += 1
                    event_impact_score += 1.5
                    event_details.append(f"🔴 {event['event']} in {days_until}d (HIGH IMPACT)")
                elif impact == "Medium":
                    event_impact_score += 0.5
                    event_details.append(f"🟡 {event['event']} in {days_until}d")
                if days_until <= 3:
                    event_impact_score += 0.5
    else:
        event_details.append("No major economic events in the next 10 days")

    upcoming_earnings = data.get("upcoming_earnings", None)
    earnings_event_details = ""
    earnings_days_until = None
    if isinstance(upcoming_earnings, dict):
        earnings_days_until = upcoming_earnings.get("days_until")
    elif isinstance(upcoming_earnings, str):
        try:
            parsed_ed = pd.to_datetime(upcoming_earnings).date()
            earnings_days_until = (parsed_ed - datetime.now().date()).days
        except Exception:
            earnings_days_until = None

    if earnings_days_until is not None and 0 <= earnings_days_until <= 10:
        event_impact_score += 2.0
        high_impact_events_coming += 1
        earnings_event_details = f"🔴 EARNINGS in {earnings_days_until} days - HIGH VOLATILITY EXPECTED"
        event_details.append(earnings_event_details)

    bullish_score = 0.0
    bearish_score = 0.0
    strong_bullish = 0
    strong_bearish = 0
    factor_details = []

    if rsi < 30:
        bullish_score += 2.5; strong_bullish += 1; factor_details.append("✅ RSI: OVERSOLD (Strong BUY)")
    elif rsi < 35:
        bullish_score += 2.0; strong_bullish += 1; factor_details.append("✅ RSI: Nearing oversold (BUY)")
    elif rsi < 40:
        bullish_score += 1.0; factor_details.append("🟡 RSI: Approaching oversold")
    elif rsi < 45:
        bullish_score += 0.5; factor_details.append("🟡 RSI: Lower neutral")
    elif rsi > 70:
        bearish_score += 2.5; strong_bearish += 1; factor_details.append("❌ RSI: OVERBOUGHT (Strong SELL)")
    elif rsi > 65:
        bearish_score += 1.0; factor_details.append("❌ RSI: Nearing overbought")
    elif rsi > 60:
        bearish_score += 0.5; factor_details.append("🟡 RSI: Upper neutral")
    else:
        factor_details.append("⚪ RSI: Neutral")

    if iv_hv_spread < -10:
        bullish_score += 2.0; strong_bullish += 1; factor_details.append("✅ IV/HV: CHEAP options (Strong BUY)")
    elif iv_hv_spread < -5:
        bullish_score += 1.0; factor_details.append("🟡 IV/HV: Slightly cheap")
    elif iv_hv_spread > 10:
        bearish_score += 1.5; strong_bearish += 1; factor_details.append("❌ IV/HV: EXPENSIVE options (Avoid)")
    elif iv_hv_spread > 5:
        bearish_score += 0.5; factor_details.append("🟡 IV/HV: Slightly expensive")
    else:
        factor_details.append("⚪ IV/HV: Fair value")

    if ema_status in ["Bullish Cross", "bullish"]:
        bullish_score += 1.5; strong_bullish += 1; factor_details.append("✅ 8/20 EMA: Bullish (Uptrend)")
    elif ema_status in ["Bearish Separation", "bearish"]:
        bearish_score += 1.5; strong_bearish += 1; factor_details.append("❌ 8/20 EMA: Bearish (Downtrend)")
    else:
        factor_details.append("⚪ 8/20 EMA: Neutral")

    if "BUY" in market_verdict and market_confidence >= 65:
        bullish_score += 1.5; strong_bullish += 1; factor_details.append(f"✅ Market Verdict: BUY ({market_confidence:.0f}%)")
    elif "WAIT" in market_verdict:
        factor_details.append("🟡 Market Verdict: WAIT")
    elif "DROP" in market_verdict:
        bearish_score += 1.5; factor_details.append("❌ Market Verdict: DROP")

    if pcr < 0.6:
        bullish_score += 1.5; strong_bullish += 1; factor_details.append(f"✅ PCR: Very Bullish ({pcr:.2f})")
    elif pcr < 0.8:
        bullish_score += 0.5; factor_details.append(f"🟡 PCR: Bullish ({pcr:.2f})")
    elif pcr > 1.2:
        bearish_score += 1.0; strong_bearish += 1; factor_details.append(f"❌ PCR: Bearish ({pcr:.2f})")
    else:
        factor_details.append(f"⚪ PCR: Neutral ({pcr:.2f})")

    if bollinger_pos < 20:
        bullish_score += 1.0; strong_bullish += 1; factor_details.append(f"✅ Bollinger: Near lower band ({bollinger_pos:.0f}%)")
    elif bollinger_pos < 30:
        bullish_score += 0.5; factor_details.append(f"🟡 Bollinger: Lower half ({bollinger_pos:.0f}%)")
    elif bollinger_pos > 80:
        bearish_score += 1.0; strong_bearish += 1; factor_details.append(f"❌ Bollinger: Near upper band ({bollinger_pos:.0f}%)")
    elif bollinger_pos > 70:
        bearish_score += 0.5; factor_details.append(f"🟡 Bollinger: Upper half ({bollinger_pos:.0f}%)")
    else:
        factor_details.append(f"⚪ Bollinger: Middle range ({bollinger_pos:.0f}%)")

    if beta > 1.5:
        factor_details.append(f"🔴 Risk: HIGH BETA ({beta:.2f}) - Moves much more than the market")
    elif beta > 1.2:
        factor_details.append(f"🟡 Risk: Elevated BETA ({beta:.2f}) - Moves more than the market")
    else:
        factor_details.append(f"🟢 Risk: Normal BETA ({beta:.2f})")

    event_penalty = 0.0
    if high_impact_events_coming >= 2:
        event_penalty = 1.5
        factor_details.append(f"⚠️ {high_impact_events_coming} high-impact events coming - REDUCE SIZE")
    elif high_impact_events_coming >= 1:
        event_penalty = 0.8
        factor_details.append("⚠️ High-impact event coming - CAUTION")
    if earnings_days_until is not None and 0 <= earnings_days_until <= 7:
        event_penalty += 1.0
        factor_details.append(f"⚠️ EARNINGS in {earnings_days_until} days - IV PREMIUM EXPENSIVE")

    net_score = bullish_score - bearish_score - event_penalty

    is_dip = (rsi < 35 and bollinger_pos < 35) or (rsi < 38 and bollinger_pos < 25)
    ema_bullish = ema_status in ["Bullish Cross", "bullish"]
    ema20 = data.get("ema20")
    if is_dip or not ema20:
        entry_zone_low, entry_zone_high = price * 0.97, price * 1.02
    else:
        # From the 20-day average up to one typical day's move (ATR) above it.
        entry_zone_low, entry_zone_high = ema20, ema20 + price * atr_pct / 100
    in_zone = round(entry_zone_low, 2) <= round(price, 2) <= round(entry_zone_high, 2)
    is_trend = ema_bullish and bool(ema20) and in_zone

    # A BUY needs every condition. The score is shown for information and does not decide.
    missing = []
    if market_up is None:
        missing.append("the S&P 500's 200-day average could not be checked")
    elif not market_up:
        missing.append("the S&P 500 is below its 200-day average")
    if above_sma_200 is None:
        missing.append("less than 200 days of price history")
    elif not above_sma_200:
        missing.append(f"price is below its 200-day average (${sma_200})")
    if not is_dip and not is_trend:
        if ema_bullish and ema20:
            missing.append(f"uptrend, but price is outside its buy zone (${entry_zone_low:.2f} to ${entry_zone_high:.2f})")
        else:
            missing.append("not in an uptrend (8-day average is below the 20-day) and not oversold")
    if earnings_days_until is not None and 0 <= earnings_days_until <= EARNINGS_BLOCK_DAYS:
        when = {0: "today", 1: "tomorrow"}.get(earnings_days_until, f"{earnings_days_until} days away")
        missing.append(f"earnings are {when}")
    earnings_unknown = earnings_days_until is None
    if earnings_unknown and BLOCK_UNKNOWN_EARNINGS:
        missing.append("the earnings date could not be found")

    signal_type = "TREND"
    setup_type = ""
    size_mult = 0.0
    sentiment_score = data.get("sentiment_score")
    if not missing:
        size_mult = 1.0
        confidence = BUY_WIN_RATE
        rec_color = "green"
        if is_dip:
            setup_type, recommendation = "DIP", "🟢 DIP BUY"
            gate_reason = "Oversold stock in a long-term uptrend"
        else:
            setup_type, recommendation = "TREND", "🟢 TREND BUY"
            gate_reason = "Uptrend, with the price close to its 20-day average"
        if earnings_unknown:
            gate_reason += ". No earnings date was found, so check it before buying"
    else:
        gate_reason = "Not a BUY: " + "; ".join(missing)
        confidence = 50
        if len(missing) == 1:
            recommendation, rec_color = "🟡 ALMOST READY", "orange"
            gate_reason = "One condition missing: " + missing[0]
        elif strong_bearish >= 2 and net_score < -1:
            recommendation, rec_color = "🔴 AVOID", "red"
            confidence = min(80, 50 + (strong_bearish * 10))
        else:
            recommendation, rec_color = "🟡 WAIT FOR BETTER ENTRY", "orange"
    summary = f"{gate_reason} | {regime_desc}"

    if setup_type and sentiment_score is not None and sentiment_score <= NEWS_VETO_SCORE:
        setup_type, size_mult = "", 0.0
        recommendation, rec_color = "🟡 WATCH (NEGATIVE NEWS)", "orange"
        gate_reason = f"Blocked by very negative news (sentiment {sentiment_score:.2f})"
        missing.append("very negative news")
        summary = gate_reason
        confidence = 50
    if gate_reason:
        factor_details.append(f"➡️ Decision: {gate_reason}")

    if setup_type:
        signal_bucket = "BUY"
    elif "AVOID" in recommendation:
        signal_bucket = "SELL"
    elif "ALMOST READY" in recommendation:
        signal_bucket = "ALMOST"
    else:
        signal_bucket = "WATCH"

    entry_status = "BUY NOW" if setup_type else ""

    # Stop and target are the same distance from the price you would pay.
    entry_price = min(max(price, entry_zone_low), entry_zone_high)
    atr_usd = price * atr_pct / 100
    stop_loss = entry_price - EXIT_ATR * atr_usd
    target_price = entry_price + EXIT_ATR * atr_usd
    target_pct = round((target_price / price - 1) * 100, 1)

    is_practice = setup_type in PRACTICE_SETUPS
    if is_practice:
        size_mult = 0.0
        recommendation, rec_color = f"🔵 {setup_type} BUY (PRACTICE)", "orange"

    base_alloc = cfg.weekly_budget / max(1, cfg.max_positions_per_week)
    alloc_usd = base_alloc * size_mult
    if not setup_type:
        position_size, position_emoji = "No position ($0)", "🔴" if signal_bucket == "SELL" else "🟡"
    elif is_practice:
        position_size, position_emoji = "Practice trade ($0)", "🔵"
    elif size_mult >= 1.0:
        position_size, position_emoji = f"Full (${alloc_usd:.0f})", "🟢"
    else:
        position_size, position_emoji = f"Reduced {size_mult:g}x (${alloc_usd:.0f})", "🟡"

    est_shares = int(alloc_usd // price) if (price > 0 and alloc_usd > 0) else 0

    return {
        "recommendation": recommendation,
        "rec_color": rec_color,
        "signal_type": signal_type,
        "summary": summary,
        "confidence": min(round(confidence), 95),
        "entry_zone_low": round(entry_zone_low, 2),
        "entry_zone_high": round(entry_zone_high, 2),
        "stop_loss": round(stop_loss, 2),
        "target_price": round(target_price, 2),
        "target_percent": target_pct,
        "position_size": position_size,
        "position_emoji": position_emoji,
        "alloc_usd": round(alloc_usd, 2),
        "est_shares": est_shares,
        "proxy_mode": cfg.proxy_mode,
        "run_mode": "PROXY_MODE" if cfg.proxy_mode else "LIVE_CATALYSTS",
        "signal_bucket": signal_bucket,  # BUY, ALMOST, WATCH or SELL
        "setup_type": setup_type,        # TREND, DIP or "" when it is not a BUY
        "is_practice": is_practice,      # True = track it, but put no money in
        "max_hold_days": MAX_HOLD_DAYS if setup_type else None,  # trading days
        "options_loaded": data.get("options_loaded", True),  # False = the score is incomplete
        "missing": missing,              # BUY conditions that fail today, empty for a BUY
        "entry_status": entry_status,    # BUY NOW or ""
        "gate_reason": gate_reason or summary,
        "earnings_date": (
            upcoming_earnings.get("date") if isinstance(upcoming_earnings, dict)
            else (upcoming_earnings if isinstance(upcoming_earnings, str) else None)
        ),
        "earnings_days_until": earnings_days_until,
        "bullish_score": bullish_score,
        "bearish_score": bearish_score,
        "net_score": net_score,
        "regime": regime_desc,
        "factor_details": factor_details,
        "strong_bullish": strong_bullish,
        "strong_bearish": strong_bearish,
        "event_details": event_details,
        "high_impact_events": high_impact_events_coming,
        "earnings_event": earnings_event_details,
        "event_impact_score": event_impact_score,
    }


def analyze_ticker(
    ticker: str,
    cfg: AnalyzerConfig,
    rec_fn,
    spy_returns: pd.Series,
    vix: float,
    sentiment_data: dict | None = None,
    has_live_feeds: bool = False,
):
    payload = build_ticker_payload(
        ticker,
        spy_returns,
        vix,
        sentiment_data=sentiment_data,
        has_live_feeds=has_live_feeds,
    )
    if not payload:
        return None
    rec = rec_fn(payload, cfg)
    return payload, rec


def evaluate_ticker(
    ticker: str,
    cfg: AnalyzerConfig,
    spy_returns: pd.Series,
    vix: float,
    sentiment_data: dict | None = None,
) -> dict | None:
    """The one final decision used by the dashboard, the daily tracker and the Saturday email.

    Returns {"payload": inputs, "rec": decision}, or None when there is no price data.
    News can only block a BUY. If no sentiment is passed in, it is fetched when the news
    keys are available, and skipped when they are not.
    """
    if sentiment_data is None:
        sentiment_data, _ = fetch_headless_sentiment(ticker)
    result = analyze_ticker(
        ticker,
        cfg,
        get_trading_recommendation,
        spy_returns,
        vix,
        sentiment_data=sentiment_data,
        has_live_feeds=sentiment_data is not None,
    )
    if not result:
        return None
    payload, rec = result
    return {"payload": payload, "rec": rec}


def select_daily_list(
    evaluations: list[dict], cfg: AnalyzerConfig, spent: float = 0.0, trades: int = 0
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split BUYs into (shortlist, also_qualified, practice), within the weekly budget.

    Dips come first, because they did slightly better in past tests, then the highest scores.
    `spent` and `trades` are the dollars and trades already used this week. Each item needs "ticker" and "rec". Every BUY gets an "alloc_usd" key: the dollars to
    use, or 0 when it only also-qualified or is a practice trade.
    """
    buys = [e for e in evaluations if e["rec"]["signal_bucket"] == "BUY"]
    buys.sort(key=lambda e: (e["rec"]["setup_type"] != "DIP", -e["rec"]["net_score"], e["ticker"]))
    remaining = max(0.0, float(cfg.weekly_budget) - spent)
    shortlist, also_qualified, practice = [], [], []
    for item in buys:
        if item["rec"].get("is_practice"):
            item["alloc_usd"] = 0.0
            practice.append(item)
            continue
        alloc = round(min(float(item["rec"]["alloc_usd"]), remaining), 2)
        if trades + len(shortlist) < cfg.max_positions_per_week and alloc > 0:
            item["alloc_usd"] = alloc
            remaining = round(remaining - alloc, 2)
            shortlist.append(item)
        else:
            item["alloc_usd"] = 0.0
            also_qualified.append(item)
    return shortlist, also_qualified, practice
