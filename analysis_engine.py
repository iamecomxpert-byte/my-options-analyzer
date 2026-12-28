# analysis_engine.py — Single source of truth for UI, Daily Tracker, and Saturday Signals
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
import requests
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


def resolve_run_mode(sentiment_data: dict | None = None, has_live_feeds: bool = False) -> tuple[bool, str]:
    """Single run-mode resolver shared by UI, Daily Tracker, and Saturday job."""
    proxy_mode = not bool(has_live_feeds and sentiment_data is not None)
    label = "PROXY_MODE" if proxy_mode else "LIVE_CATALYSTS"
    return proxy_mode, label


def fetch_upcoming_earnings_date(ticker: str) -> dict | None:
    """Return normalized dict with earnings date and days_until (shared calendar -> earnings_dates fallback)."""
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


def fetch_options_metrics(ticker: str, spot_price: float, hv20_pct: float = 0.0, expiry: str | None = None) -> dict:
    """Single source for PCR, ATM IV, and IV/HV spread across UI and headless jobs."""
    t = yf.Ticker(ticker)
    try:
        exps = t.options
        if not exps:
            return {"pcr": 0.85, "iv_hv_spread": 0.0, "atm_iv": None, "skew_pct": 0.0}
        target_expiry = expiry if (expiry and expiry in exps) else exps[0]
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
        return {"pcr": pcr, "iv_hv_spread": iv_hv_spread, "atm_iv": atm_iv, "skew_pct": skew_pct}
    except Exception:
        return {"pcr": 0.85, "iv_hv_spread": 0.0, "atm_iv": None, "skew_pct": 0.0}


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

    close = hist["Close"].dropna()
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
    vol_20_avg = float(hist["Volume"].tail(20).mean()) if "Volume" in hist else 0.0
    vol_ratio_20d = round(float(hist["Volume"].iloc[-1]) / vol_20_avg, 2) if vol_20_avg > 0 else None
    extended_no_vol_confirm = bool(
        above_sma_200
        and dist_high_52w_pct is not None and dist_high_52w_pct >= -3.0
        and (vol_ratio_20d is None or vol_ratio_20d < 1.15)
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
    weighted_verdict, weighted_confidence = calculate_weighted_verdict(
        vix=vix,
        rsi=rsi,
        iv_hv_spread=iv_hv_spread,
        sentiment_score=sentiment_score if sentiment_score is not None else 0.0,
        skew=skew_pct,
        beta=beta,
    )

    return {
        "price": round(price, 2),
        "rsi": round(rsi, 2),
        "ema_status": ema_status,
        "bollinger_pos": round(bb_pos, 2),
        "atr_pct": round(atr_pct, 2),
        "beta": round(beta, 2),
        "iv_hv_spread": iv_hv_spread,
        "skew_pct": skew_pct,
        "pcr": opt["pcr"],
        "market_verdict": weighted_verdict,
        "market_confidence": weighted_confidence,
        "sentiment_score": sentiment_score,
        "vix": round(vix, 2),
        "economic_events": [],
        "upcoming_earnings": fetch_upcoming_earnings_date(ticker),
        "sma_200": round(sma_200, 2) if sma_200 is not None else None,
        "above_sma_200": above_sma_200,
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
        buy_threshold = 1.0
        strong_buy_threshold = 3.0
    elif vix < 20:
        regime_desc = "Optimal - Normal volatility regime"
        buy_threshold = 1.5
        strong_buy_threshold = 3.5
    elif vix < 25:
        regime_desc = "Elevated Volatility - Options expensive, higher gamma potential"
        buy_threshold = 2.5
        strong_buy_threshold = 4.5
    else:
        regime_desc = "High Volatility - Options overpriced, caution advised"
        buy_threshold = 3.5
        strong_buy_threshold = 5.5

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
    gate_status = data.get("gate_status", "PASS")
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
        factor_details.append(f"🔴 Risk: HIGH BETA ({beta:.2f}) - Position size reduced")
    elif beta > 1.2:
        factor_details.append(f"🟡 Risk: Elevated BETA ({beta:.2f}) - Position size reduced")
    else:
        factor_details.append(f"🟢 Risk: Normal BETA ({beta:.2f})")

    event_penalty = 0.0
    if high_impact_events_coming >= 2:
        event_penalty = 1.5
        factor_details.append(f"⚠️ {high_impact_events_coming} high-impact events coming - REDUCE SIZE")
    elif high_impact_events_coming >= 1:
        event_penalty = 0.8
        factor_details.append("⚠️ High-impact event coming - CAUTION")
    if earnings_days_until is not None and earnings_days_until <= 7:
        event_penalty += 1.0
        factor_details.append(f"⚠️ EARNINGS in {earnings_days_until} days - IV PREMIUM EXPENSIVE")

    net_score = bullish_score - bearish_score - event_penalty

    if rsi < 30:
        entry_zone_low, entry_zone_high = price * 0.97, price * 1.02
    elif rsi < 40:
        entry_zone_low, entry_zone_high = price * 0.92, price * 0.97
    elif ema_status in ["Bearish Separation", "bearish"]:
        entry_zone_low, entry_zone_high = price * 0.88, price * 0.94
    else:
        entry_zone_low, entry_zone_high = price * 0.95, price * 0.98

    if high_impact_events_coming >= 1:
        entry_zone_low *= 0.97
        entry_zone_high *= 0.98

    stop_pct = 0.18 if beta > 1.5 else (0.12 if beta > 1.2 else 0.08)
    if high_impact_events_coming >= 1:
        stop_pct += 0.03
    raw_stop_loss = price * (1 - stop_pct)
    stop_loss = min(raw_stop_loss, entry_zone_low * (1 - max(0.03, min(stop_pct * 0.5, 0.08))))

    relief_match = (
        (rsi < cfg.bounce_rsi_max and bollinger_pos < cfg.bounce_bb_max)
        or (rsi < cfg.bounce_alt_rsi_max and bollinger_pos < cfg.bounce_alt_bb_max)
    )
    signal_type = "TREND"

    if strong_bullish >= 2 and net_score >= strong_buy_threshold:
        recommendation, rec_color = "🟢 STRONG BUY", "green"
        summary = f"Multiple strong bullish signals + {regime_desc}"
        confidence = min(95, 75 + (strong_bullish * 8) + (net_score * 3))
    elif net_score >= buy_threshold and strong_bullish >= 1:
        recommendation, rec_color = "🟢 BUY", "green"
        summary = f"Favorable conditions in {regime_desc}"
        confidence = min(90, 60 + (strong_bullish * 8) + (net_score * 2))
    elif cfg.enable_bounce_buy and relief_match:
        recommendation, rec_color = "🟡 BOUNCE_BUY", "orange"
        signal_type = "BOUNCE"
        summary = f"Opt-in relief bounce (RSI {rsi:.1f}, BB%B {bollinger_pos:.0f}%) + {regime_desc}"
        confidence = 68
    elif net_score >= buy_threshold - 0.5:
        recommendation, rec_color = "🟡 LEANING BUY - WAIT", "orange"
        summary = "Conditions are improving, wait for confirmation"
        confidence = min(75, 50 + (net_score * 8))
    elif strong_bullish == 0 and strong_bearish == 0 and abs(net_score) < 1:
        recommendation, rec_color = "🟡 NEUTRAL - MONITOR", "orange"
        summary = "Mixed signals - monitor for clearer direction"
        confidence = 50
    elif strong_bearish >= 2 and net_score < -1:
        recommendation, rec_color = "🔴 AVOID", "red"
        summary = f"Strong bearish signals in {regime_desc} - stay away"
        confidence = min(80, 50 + (strong_bearish * 10))
    else:
        recommendation, rec_color = "🟡 WAIT FOR BETTER ENTRY", "orange"
        summary = f"Not enough bullish confirmation in {regime_desc}"
        confidence = max(35, 45 + (net_score * 4))

    # 200-SMA sizing modifier (starter 0.5x on pullback/relief BUY; WATCH on non-pullback below 200SMA)
    sma_200_mult = 1.0
    if above_sma_200 is False and "BUY" in recommendation:
        is_pullback_setup = (signal_type == "BOUNCE") or (rsi < 45.0) or (bollinger_pos < 35.0)
        if is_pullback_setup:
            sma_200_mult = 0.5
            recommendation = f"{recommendation} (0.5x 200SMA)"
            summary = f"Below 200-SMA ({sma_200}) — 0.5x starter size; {summary}"
            factor_details.append(f"🟡 200-SMA Sizing: Below ${sma_200} (0.5x starter)")
        else:
            sma_200_mult = 0.0
            recommendation, rec_color = "🟡 WATCH (BELOW 200SMA)", "orange"
            signal_type = "TREND"
            summary = f"Below 200-SMA ({sma_200}) without pullback setup — WATCH (0x size)"
            confidence = min(confidence, 55)
            factor_details.append(f"⛔ 200-SMA Sizing: Below ${sma_200} (0x size)")
    elif gate_status == "WAIT_FOR_CONFIRMATION" and recommendation in ("🟢 BUY", "🟢 STRONG BUY"):
        recommendation, rec_color = "🟡 LEANING BUY - WAIT", "orange"
        summary = f"Extended near highs without volume confirmation — {summary}"
        confidence = min(confidence, 65)
        factor_details.append("⚠️ Gate: Extended near highs without volume confirmation")

    if high_impact_events_coming >= 1 and "BUY" in recommendation:
        summary += " - Scale in gradually (50% now, 50% after events)"

    rsi_adj = 2.0 if rsi < 30 else (1.5 if rsi < 40 else (1.0 if rsi < 50 else 0.8))
    spread_boost = 1.5 if iv_hv_spread < -10 else (1.2 if iv_hv_spread < -5 else (0.8 if iv_hv_spread > 10 else 1.0))
    beta_boost = 1.4 if beta > 1.5 else (1.2 if beta > 1.2 else (0.7 if beta < 0.8 else 1.0))
    regime_boost = 0.7 if vix < 12 else (1.0 if vix < 20 else (1.2 if vix < 25 else 0.9))
    trend_boost = 1.1 if ema_status in ["Bullish Cross", "bullish"] else (0.9 if ema_status in ["Bearish Separation", "bearish"] else 1.0)
    bb_boost = 1.2 if bollinger_pos < 20 else (0.8 if bollinger_pos > 80 else 1.0)
    event_target_boost = 1.15 if high_impact_events_coming >= 1 else 1.0
    bounce_mult = cfg.bounce_target_mult if signal_type == "BOUNCE" else 1.0

    target_pct = (
        (atr_pct * 1.2)
        * rsi_adj
        * spread_boost
        * beta_boost
        * regime_boost
        * trend_boost
        * bb_boost
        * event_target_boost
        * bounce_mult
    )
    target_pct = round(max(3.0, min(25.0, target_pct)), 1)
    target_price = price * (1 + target_pct / 100)

    base_alloc = cfg.weekly_budget / max(1, cfg.max_positions_per_week)
    if "AVOID" in recommendation or sma_200_mult == 0.0:
        alloc_usd = 0.0
        position_size, position_emoji = "Stand Aside ($0)", "🔴"
    elif signal_type == "BOUNCE":
        alloc_usd = base_alloc * cfg.bounce_size_mult * sma_200_mult
        position_size, position_emoji = f"Half Bounce (${alloc_usd:.0f})", "🟡"
    elif beta > 1.5:
        alloc_usd = base_alloc * 0.50 * sma_200_mult
        position_size, position_emoji = f"Quarter/Reduced (${alloc_usd:.0f})", "🟡"
    elif high_impact_events_coming >= 2:
        alloc_usd = base_alloc * 0.50 * sma_200_mult
        position_size, position_emoji = f"Reduced Event Risk (${alloc_usd:.0f})", "🔴"
    else:
        alloc_usd = base_alloc * sma_200_mult
        position_size, position_emoji = (
            f"Starter 0.5x (${alloc_usd:.0f})" if sma_200_mult < 1.0 else f"Full (${alloc_usd:.0f})",
            "🟡" if sma_200_mult < 1.0 else "🟢",
        )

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
        "signal_bucket": (
            "BUY" if "BUY" in recommendation
            else ("SELL" if "AVOID" in recommendation else "WATCH")
        ),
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

    if gate == "FAIL" or sat_b == "WATCH":
        return {
            "final_rec": sat_rec or "🟡 WATCH (BELOW 200SMA)",
            "final_bucket": "WATCH",
            "final_alloc": 0.0,
            "reason": f"Saturday gate ({gate})",
        }
    if gate == "WAIT_FOR_CONFIRMATION":
        return {
            "final_rec": "🟡 WAIT FOR CONFIRMATION",
            "final_bucket": "WATCH",
            "final_alloc": 0.0,
            "reason": "Extended near highs without volume confirmation",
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
    if gate == "BELOW_200SMA":
        final_alloc = round(final_alloc * 0.5, 2)
        return {
            "final_rec": "🟢 BUY (0.5x 200SMA)",
            "final_bucket": "BUY",
            "final_alloc": final_alloc,
            "reason": "Aligned (200SMA 0.5x starter)",
        }
    return {
        "final_rec": "🟢 BUY",
        "final_bucket": "BUY",
        "final_alloc": final_alloc,
        "reason": "Aligned (Saturday + Live)",
    }


def evaluate_two_key_decision(
    ticker: str,
    cfg: AnalyzerConfig,
    spy_returns: pd.Series,
    vix: float,
    live_sentiment: dict | None = None,
    has_live_feeds: bool = False,
) -> dict | None:
    """
    Single headless/UI two-key evaluator:
    - Key 1: Headless/Saturday engine in PROXY_MODE (no external sentiment).
    - Key 2: Live-catalyst engine using Finnhub/Groq sentiment if available (fail-closed if missing).
    """
    sat_cfg = AnalyzerConfig(
        enable_bounce_buy=cfg.enable_bounce_buy,
        bounce_rsi_max=cfg.bounce_rsi_max,
        bounce_bb_max=cfg.bounce_bb_max,
        bounce_alt_rsi_max=cfg.bounce_alt_rsi_max,
        bounce_alt_bb_max=cfg.bounce_alt_bb_max,
        bounce_target_mult=cfg.bounce_target_mult,
        bounce_size_mult=cfg.bounce_size_mult,
        weekly_budget=cfg.weekly_budget,
        max_positions_per_week=cfg.max_positions_per_week,
        proxy_mode=True,
        require_exit_alarms=cfg.require_exit_alarms,
    )
    sat_result = analyze_ticker(ticker, sat_cfg, get_trading_recommendation, spy_returns, vix)
    if not sat_result:
        return None
    sat_payload, sat_rec_dict = sat_result

    fetched_sentiment, fetched_live = fetch_headless_sentiment(ticker) if live_sentiment is None else (live_sentiment, has_live_feeds)
    live_proxy, live_mode_label = resolve_run_mode(fetched_sentiment, has_live_feeds=fetched_live)
    live_cfg = AnalyzerConfig(
        enable_bounce_buy=cfg.enable_bounce_buy,
        bounce_rsi_max=cfg.bounce_rsi_max,
        bounce_bb_max=cfg.bounce_bb_max,
        bounce_alt_rsi_max=cfg.bounce_alt_rsi_max,
        bounce_alt_bb_max=cfg.bounce_alt_bb_max,
        bounce_target_mult=cfg.bounce_target_mult,
        bounce_size_mult=cfg.bounce_size_mult,
        weekly_budget=cfg.weekly_budget,
        max_positions_per_week=cfg.max_positions_per_week,
        proxy_mode=live_proxy,
        require_exit_alarms=cfg.require_exit_alarms,
    )
    live_result = analyze_ticker(
        ticker,
        live_cfg,
        get_trading_recommendation,
        spy_returns,
        vix,
        sentiment_data=fetched_sentiment,
        has_live_feeds=fetched_live,
    )
    if not live_result:
        return None
    live_payload, live_rec_dict = live_result

    sat_bucket = str(sat_rec_dict.get("signal_bucket", "WATCH")).upper()
    sat_rec_text = str(sat_rec_dict.get("recommendation", "🟡 WATCH"))
    sat_alloc = float(sat_rec_dict.get("alloc_usd", 0.0) or 0.0)

    ui_bucket = str(live_rec_dict.get("signal_bucket", "WATCH")).upper()
    ui_rec_text = str(live_rec_dict.get("recommendation", "🟡 WATCH"))
    ui_alloc = float(live_rec_dict.get("alloc_usd", 0.0) or 0.0)

    gate_status = str(live_payload.get("gate_status") or sat_payload.get("gate_status") or "PASS")
    ema_status = str(live_payload.get("ema_status") or sat_payload.get("ema_status") or "")
    sentiment_score = (
        float(fetched_sentiment["sentiment_score"])
        if isinstance(fetched_sentiment, dict) and fetched_sentiment.get("sentiment_score") is not None
        else None
    )

    gated = combine_two_keys(
        sat_bucket=sat_bucket,
        sat_rec=sat_rec_text,
        sat_alloc=sat_alloc,
        gate_status=gate_status,
        ui_rec=ui_rec_text,
        ui_bucket=ui_bucket,
        ema_status=ema_status,
        sentiment_score=sentiment_score,
        ui_alloc=ui_alloc,
        allow_conflict_half_size=False,
    )

    merged_rec = dict(sat_rec_dict)
    merged_rec["recommendation"] = gated["final_rec"]
    merged_rec["signal_bucket"] = gated["final_bucket"]
    merged_rec["alloc_usd"] = gated["final_alloc"]
    merged_rec["gate_reason"] = gated["reason"]
    merged_rec["live_mode"] = live_mode_label
    merged_rec["two_key_gate"] = gated

    return {
        "payload": live_payload,
        "sat_rec": sat_rec_dict,
        "live_rec": live_rec_dict,
        "rec": merged_rec,
        "gated": gated,
    }
