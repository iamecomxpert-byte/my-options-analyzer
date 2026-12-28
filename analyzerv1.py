import streamlit as st
import yfinance as yf
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm
from dataclasses import dataclass
from groq import Groq
import time
import warnings
warnings.filterwarnings('ignore')

# --- PAGE CONFIG MUST BE FIRST ---
st.set_page_config(page_title="Analyst Pro Options Suite v7", layout="wide")

def _fallback_combine_two_keys(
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


try:
    from analysis_engine import AnalyzerConfig, resolve_run_mode
    try:
        from analysis_engine import combine_two_keys as _ae_combine_two_keys
        combine_two_keys = _ae_combine_two_keys
    except ImportError:
        combine_two_keys = _fallback_combine_two_keys
except ImportError:
    combine_two_keys = _fallback_combine_two_keys
    try:
        from analysis_engine import AnalyzerConfig, resolve_run_mode
    except ImportError:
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

        def resolve_run_mode(*args, **kwargs):
            return True, "PROXY_MODE"


def apply_two_key_gate_alignment(
    decision: dict,
    decision_data: dict,
    cfg: AnalyzerConfig,
    gate_status: str,
    ema_status: str,
    sentiment_data: dict | None,
    sentiment_score: float | None,
    spot_price: float | None,
) -> dict:
    """Align dashboard/AI recommendations with the shared two-key gate."""
    aligned = dict(decision or {})
    ui_rec = str(aligned.get("recommendation", "🟡 WAIT"))
    ui_bucket = str(
        aligned.get("signal_bucket")
        or (
            "BUY"
            if "BUY" in ui_rec.upper()
            else ("SELL" if "AVOID" in ui_rec.upper() or "SELL" in ui_rec.upper() else "WATCH")
        )
    ).upper()

    sat_bucket = str(decision_data.get("sat_bucket") or aligned.get("sat_bucket") or ui_bucket).upper()
    sat_rec = str(decision_data.get("sat_rec") or aligned.get("sat_rec") or ui_rec)
    sat_alloc = float(decision_data.get("sat_alloc", aligned.get("alloc_usd", 0.0)) or 0.0)
    ui_alloc = float(aligned.get("alloc_usd", 0.0) or 0.0)

    sent_val = float(sentiment_score) if (sentiment_data is not None and sentiment_score is not None) else None

    combine_fn = combine_two_keys or _fallback_combine_two_keys
    gated = combine_fn(
        sat_bucket=sat_bucket,
        sat_rec=sat_rec,
        sat_alloc=sat_alloc,
        gate_status=gate_status,
        ui_rec=ui_rec,
        ui_bucket=ui_bucket,
        ema_status=ema_status,
        sentiment_score=sent_val,
        ui_alloc=ui_alloc,
        allow_conflict_half_size=False,
    )

    final_bucket = str(gated.get("final_bucket", "WATCH")).upper()
    final_rec = str(gated.get("final_rec", ui_rec))
    final_alloc = float(gated.get("final_alloc", 0.0) or 0.0)

    # 200-SMA sizing-multiplier audit: allow 0.5x starter only on valid pullback/relief BUY setups
    if (gate_status or "").upper() == "BELOW_200SMA" and final_bucket == "BUY":
        rsi_val = float(decision_data.get("rsi", 50.0) or 50.0)
        bb_pos = float(decision_data.get("bollinger_pos", 50.0) or 50.0)
        sig_type = str(aligned.get("signal_type", "")).upper()
        is_pullback_setup = (sig_type == "BOUNCE") or (rsi_val < 45.0) or (bb_pos < 35.0)
        if not is_pullback_setup:
            final_bucket = "WATCH"
            final_rec = "🟡 WATCH (BELOW 200SMA)"
            final_alloc = 0.0
            gated = dict(gated)
            gated["final_bucket"] = final_bucket
            gated["final_rec"] = final_rec
            gated["final_alloc"] = final_alloc
            gated["reason"] = "Below 200SMA without pullback/relief setup"

    aligned["recommendation"] = final_rec
    aligned["signal_bucket"] = final_bucket
    aligned["gate_status"] = gate_status
    aligned["gate_reason"] = gated.get("reason", "")
    aligned["two_key_gate"] = gated
    aligned["proxy_mode"] = bool(getattr(cfg, "proxy_mode", True))
    aligned["run_mode"] = "PROXY_MODE" if aligned["proxy_mode"] else "LIVE_CATALYSTS"

    if final_bucket != "BUY":
        aligned["alloc_usd"] = 0.0
        aligned["est_shares"] = 0
        aligned["rec_color"] = "red" if final_bucket == "SELL" else "orange"
    else:
        aligned["alloc_usd"] = final_alloc
        aligned["est_shares"] = int(final_alloc // spot_price) if (spot_price and spot_price > 0) else 0
        aligned["rec_color"] = "green"

    return aligned

# --- SIMPLE CACHE FOR AI RESPONSES ---
class SimpleCache:
    def __init__(self, ttl_seconds=300):
        self.cache = {}
        self.ttl = ttl_seconds
    
    def get(self, key):
        if key in self.cache:
            entry = self.cache[key]
            if datetime.now() < entry['expires']:
                return entry['data']
            else:
                del self.cache[key]
        return None
    
    def set(self, key, value):
        self.cache[key] = {
            'data': value,
            'expires': datetime.now() + timedelta(seconds=self.ttl)
        }

# --- CACHING FOR YFINANCE DATA ---
@st.cache_data(ttl=300, show_spinner=False)
def get_cached_option_chain(ticker, expiry):
    try:
        stock = yf.Ticker(ticker)
        opt_chain = stock.option_chain(expiry)
        return opt_chain.calls, opt_chain.puts
    except Exception as e:
        st.error(f"Error fetching option chain: {str(e)}")
        return None, None

@st.cache_data(ttl=300, show_spinner=False)
def get_cached_stock_history(ticker, period="100d"):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist is None or hist.empty or 'Close' not in hist.columns or hist['Close'].isna().all():
            return pd.DataFrame()
        return hist
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=300, show_spinner=False)
def get_cached_stock_info(ticker):
    try:
        stock = yf.Ticker(ticker)
        return dict(stock.info)
    except Exception as e:
        st.error(f"Error fetching stock info: {str(e)}")
        return None

@st.cache_data(ttl=60, show_spinner=False)
def get_cached_current_price(ticker):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1d")
        if not hist.empty and 'Close' in hist.columns and pd.notna(hist['Close'].iloc[-1]):
            return float(hist['Close'].iloc[-1])
        hist_5d = stock.history(period="5d")
        if not hist_5d.empty and 'Close' in hist_5d.columns and pd.notna(hist_5d['Close'].iloc[-1]):
            return float(hist_5d['Close'].iloc[-1])
        info = stock.info
        if info:
            for key in ['regularMarketPrice', 'currentPrice', 'lastClose', 'previousClose']:
                val = info.get(key)
                if isinstance(val, (int, float)) and pd.notna(val):
                    return float(val)
        return None
    except Exception:
        return None

# ========================
# ADVANCED QUANT FUNCTIONS
# ========================

def calculate_atr(df, period=14):
    try:
        high, low, close = df['High'], df['Low'], df['Close']
        tr = pd.concat([high - low, abs(high - close.shift()), abs(low - close.shift())], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        last_atr, last_close = atr.iloc[-1], close.iloc[-1]
        if pd.notna(last_atr) and pd.notna(last_close) and last_close > 0:
            return round(last_atr, 2), round((last_atr / last_close) * 100, 1)
        return 0.0, 0.0
    except Exception:
        return 0.0, 0.0

def calculate_rsi(df, period=14):
    try:
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return round(rsi.iloc[-1], 1) if pd.notna(rsi.iloc[-1]) else 50.0
    except Exception:
        return 50.0

def calculate_hv(df, period=20):
    try:
        returns = np.log(df['Close'] / df['Close'].shift(1))
        hv = returns.rolling(window=period).std() * np.sqrt(252)
        return round(hv.iloc[-1] * 100, 1) if pd.notna(hv.iloc[-1]) else 0.0
    except Exception:
        return 0.0

def calculate_dynamic_targets(stock_price, option_price, delta, gamma, theta, days=5, target_gain_pct=0.50):
    try:
        target_option = option_price * (1 + target_gain_pct)
        target_gain = target_option - option_price
        a, b, c = 0.5 * gamma, delta, (theta * days) - target_gain
        if a != 0 and (b**2 - 4*a*c) >= 0:
            target_stock = stock_price + (-b + np.sqrt(b**2 - 4*a*c)) / (2*a)
        else:
            target_stock = stock_price + (target_gain / delta) if delta > 0 else stock_price * 1.05
        stop_option = option_price * 0.75
        stop_gain = stop_option - option_price
        c_stop = (theta * days) - stop_gain
        if a != 0 and (b**2 - 4*a*c_stop) >= 0:
            stop_stock = stock_price + (-b + np.sqrt(b**2 - 4*a*c_stop)) / (2*a)
        else:
            stop_stock = stock_price * 0.97
        return max(target_stock, stock_price * 1.01), max(stop_stock, stock_price * 0.90)
    except Exception:
        return stock_price * 1.05, stock_price * 0.95

# ========================
# MACRO & SECTOR CONTEXT FUNCTIONS
# ========================

def get_macro_data():
    macro_data = {'vix': get_vix()}
    regime_text, regime_desc = get_market_regime(macro_data['vix'])
    macro_data['regime'] = regime_text
    macro_data['regime_description'] = regime_desc
    try:
        spy_hist = yf.Ticker("SPY").history(period="5d")
        if not spy_hist.empty:
            spy_close = spy_hist['Close']
            macro_data['spy_change_5d'] = round(((spy_close.iloc[-1] / spy_close.iloc[0]) - 1) * 100, 1)
            macro_data['spy_price'] = round(spy_close.iloc[-1], 2)
    except Exception:
        macro_data['spy_change_5d'], macro_data['spy_price'] = 0, 0
    sector_etfs = {'Semiconductors': 'SMH', 'Technology': 'XLK', 'Quantum/Computing': 'QTUM'}
    sector_data = {}
    for sector_name, etf_ticker in sector_etfs.items():
        try:
            etf_hist = yf.Ticker(etf_ticker).history(period="5d")
            if not etf_hist.empty:
                etf_close = etf_hist['Close']
                sector_data[sector_name] = {
                    'change_5d': round(((etf_close.iloc[-1] / etf_close.iloc[0]) - 1) * 100, 1),
                    'price': round(etf_close.iloc[-1], 2),
                }
        except Exception:
            pass
    macro_data['sector_data'] = sector_data
    macro_data['economic_events'] = get_economic_events(days_ahead=10)
    try:
        vx_hist = yf.Ticker("VX").history(period="5d")
        macro_data['vix_close'] = vx_hist['Close'].iloc[-1] if not vx_hist.empty else macro_data['vix']
    except Exception:
        macro_data['vix_close'] = macro_data['vix']
    return macro_data

def get_sector_for_ticker(ticker):
    try:
        info = yf.Ticker(ticker).info
        return info.get('sector', 'Unknown'), info.get('industry', 'Unknown')
    except Exception:
        return 'Unknown', 'Unknown'

def get_market_events_today():
    try:
        api_key = st.secrets.get("FINNHUB_API_KEY")
        if not api_key:
            return []
        resp = requests.get("https://finnhub.io/api/v1/news", params={'category': 'general', 'token': api_key})
        return (resp.json() or [])[:3] if resp.status_code == 200 else []
    except Exception:
        return []

def get_economic_events(days_ahead=15):
    try:
        api_key = st.secrets.get("FINNHUB_API_KEY")
        if not api_key:
            return []
        resp = requests.get("https://finnhub.io/api/v1/news", params={'category': 'general', 'token': api_key})
        if resp.status_code != 200:
            return []
        articles = resp.json() or []
        economic_keywords = [
            'Fed', 'FOMC', 'CPI', 'PPI', 'Nonfarm', 'Payrolls', 'Unemployment', 'GDP',
            'Retail Sales', 'ISM', 'PMI', 'Consumer Confidence', 'Inflation', 'Interest Rate',
            'Powell', 'Housing', 'Durable Goods', 'Trade', 'Jobs', 'Claim', 'Manufacturing',
            'Services', 'Consumer Price'
        ]
        high_impact_keywords = ['FOMC', 'Fed', 'CPI', 'Nonfarm Payrolls', 'Interest Rate', 'Powell', 'GDP', 'Inflation']
        events, seen = [], set()
        for article in articles[:30]:
            headline = article.get('headline', '')
            text = (headline + ' ' + article.get('summary', '')).lower()
            if not any(k.lower() in text for k in economic_keywords):
                continue
            ts = article.get('datetime', 0)
            if not ts:
                continue
            event_date = datetime.fromtimestamp(ts).date()
            days_until = (event_date - datetime.now().date()).days
            if days_until < 0 or days_until > days_ahead:
                continue
            impact = "High" if any(hk.lower() in text for hk in high_impact_keywords) else "Medium"
            clean_headline = headline[:80] + ("..." if len(headline) > 80 else "")
            key = f"{clean_headline}_{event_date}"
            if key in seen:
                continue
            seen.add(key)
            events.append({
                'date': event_date, 'days_until': days_until, 'event': clean_headline,
                'impact': impact, 'country': article.get('source', 'US'),
                'actual': '', 'forecast': '', 'previous': '', 'unit': '',
                'source': article.get('source', 'Unknown'), 'url': article.get('url', '#')
            })
        events.sort(key=lambda x: x['date'])
        return events[:10]
    except Exception:
        return []

def get_upcoming_earnings(ticker, days_ahead=10):
    try:
        earnings_date = get_earnings_date(ticker)
        if earnings_date is None:
            return None
        days_until = (earnings_date - datetime.now().date()).days
        if 0 <= days_until <= days_ahead:
            return {'date': earnings_date, 'days_until': days_until, 'event': 'Earnings Release', 'impact': 'High', 'ticker': ticker}
        return None
    except Exception:
        return None

def get_stock_news(ticker, limit=5):
    try:
        api_key = st.secrets.get("FINNHUB_API_KEY")
        if not api_key:
            return []
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        resp = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={'symbol': ticker, 'from': start_date.strftime('%Y-%m-%d'), 'to': end_date.strftime('%Y-%m-%d'), 'token': api_key},
        )
        if resp.status_code != 200:
            return []
        return [
            {
                'headline': item.get('headline', 'No title'),
                'summary': item.get('summary', '')[:200],
                'source': item.get('source', 'Unknown'),
                'datetime': datetime.fromtimestamp(item.get('datetime', 0)).strftime('%Y-%m-%d %H:%M'),
                'url': item.get('url', '#'),
            }
            for item in (resp.json() or [])[:limit]
        ]
    except Exception:
        return []

# ========================
# PUT/CALL RATIO, BETA, SKEW, TERM STRUCTURE, MAX PAIN
# ========================

def calculate_put_call_ratio(ticker, expiry):
    try:
        calls_df, puts_df = get_cached_option_chain(ticker, expiry)
        if calls_df is None or puts_df is None:
            return None, None, None, None, None
        call_volume = calls_df['volume'].sum() if 'volume' in calls_df.columns else 0
        put_volume = puts_df['volume'].sum() if 'volume' in puts_df.columns else 0
        if call_volume == 0:
            return None, None, None, None, None
        pc_ratio = put_volume / call_volume
        if pc_ratio > 1.2:
            sentiment, interp = "🔴 Bearish (High put volume)", "Market participants are hedging or expecting downside"
        elif pc_ratio < 0.8:
            sentiment, interp = "🟢 Bullish (High call volume)", "Market participants are optimistic"
        else:
            sentiment, interp = "⚪ Neutral", "Balanced sentiment between puts and calls"
        return round(pc_ratio, 2), sentiment, interp, call_volume, put_volume
    except Exception:
        return None, None, None, None, None

def calculate_beta(ticker, market_ticker="SPY", period="1y"):
    try:
        s_hist = yf.Ticker(ticker).history(period=period)
        m_hist = yf.Ticker(market_ticker).history(period=period)
        if s_hist.empty or m_hist.empty:
            return 1.0, "Insufficient data"
        sr = s_hist['Close'].pct_change().dropna()
        mr = m_hist['Close'].pct_change().dropna()
        idx = sr.index.intersection(mr.index)
        if len(idx) < 30:
            return 1.0, "Insufficient data"
        var = np.var(mr[idx])
        if var == 0:
            return 1.0, "Calculation error"
        beta = np.cov(sr[idx], mr[idx])[0][1] / var
        if beta > 1.5:
            interp = "🔴 HIGH BETA - Significantly more volatile than market"
        elif beta > 1.2:
            interp = "🟡 ELEVATED BETA - More volatile than market"
        elif beta > 0.8:
            interp = "🟢 MARKET BETA - Similar volatility to market"
        elif beta > 0.5:
            interp = "🟡 LOW BETA - Less volatile than market"
        else:
            interp = "🔵 VERY LOW BETA - Defensive stock"
        return round(beta, 2), interp
    except Exception as e:
        return 1.0, f"Error: {str(e)[:50]}"

def calculate_iv_hv_spread(current_iv, hv):
    if current_iv is None or hv == 0:
        return 0, "N/A"
    spread = (current_iv * 100) - hv
    status = "🔴 Expensive (IV > HV)" if spread > 10 else ("🟢 Cheap (IV < HV)" if spread < -10 else "🟡 Fair (IV ≈ HV)")
    return round(spread, 1), status

def calculate_skew(calls_df, puts_df, current_price, at_the_money_strike=None):
    try:
        atm = current_price if at_the_money_strike is None else at_the_money_strike
        c_atm = calls_df.iloc[(calls_df['strike'] - atm).abs().argsort()[:1]]
        p_atm = puts_df.iloc[(puts_df['strike'] - atm).abs().argsort()[:1]]
        c_iv = c_atm['impliedVolatility'].iloc[0] if not c_atm.empty else 0
        p_iv = p_atm['impliedVolatility'].iloc[0] if not p_atm.empty else 0
        skew = (p_iv - c_iv) if (p_iv and c_iv) else 0
        status = "⚠️ Negative Skew (Puts expensive - Bearish bias)" if skew > 0.05 else ("✅ Positive Skew (Calls expensive - Bullish bias)" if skew < -0.05 else "⚪ Neutral Skew")
        return round(skew * 100, 1), status
    except Exception:
        return 0, "N/A"

def calculate_term_structure(ticker, expiries):
    term_data = []
    for exp in expiries[:5]:
        try:
            calls, _ = get_cached_option_chain(ticker, exp)
            if calls is not None and not calls.empty:
                atm_idx = (calls['strike'] - st.session_state.price).abs().argsort()[:3]
                days = (pd.to_datetime(exp).date() - datetime.now().date()).days
                term_data.append({'expiry': exp, 'days': days, 'iv': calls.iloc[atm_idx]['impliedVolatility'].mean()})
        except Exception:
            continue
    if len(term_data) >= 2:
        structure = "🟢 Contango (Upward sloping - Normal)" if term_data[0]['iv'] < term_data[-1]['iv'] else "🔴 Backwardation (Downward sloping - Stress)"
        return term_data, structure
    return term_data, "Insufficient data"

def calculate_max_pain(calls_df, puts_df, strikes):
    try:
        spot = st.session_state.get('price')
        if not spot or spot <= 0 or calls_df is None or calls_df.empty or puts_df is None or puts_df.empty:
            return None
        low_band, high_band = spot * 0.5, spot * 1.5
        valid_strikes = [s for s in strikes if s is not None and pd.notna(s) and low_band <= float(s) <= high_band]
        calls_v = calls_df[calls_df['strike'].between(low_band, high_band)]
        puts_v = puts_df[puts_df['strike'].between(low_band, high_band)]
        max_pain, min_pain = None, float('inf')
        for strike in valid_strikes:
            cp = pp = 0.0
            cm = calls_v[calls_v['strike'] == strike]
            if not cm.empty and 'openInterest' in cm.columns:
                oi = float(cm['openInterest'].fillna(0).iloc[0])
                if oi > 0:
                    cp = oi * max(0.0, spot - float(strike)) / 100.0
            pm = puts_v[puts_v['strike'] == strike]
            if not pm.empty and 'openInterest' in pm.columns:
                oi = float(pm['openInterest'].fillna(0).iloc[0])
                if oi > 0:
                    pp = oi * max(0.0, float(strike) - spot) / 100.0
            if (cp + pp) < min_pain:
                min_pain, max_pain = cp + pp, float(strike)
        return max_pain
    except Exception:
        return None

def get_vix():
    try:
        hist = yf.Ticker("^VIX").history(period="1d")
        return round(hist['Close'].iloc[-1], 1) if not hist.empty else 15.0
    except Exception:
        return 15.0

def get_market_regime(vix):
    if vix < 12:
        return "🟢 LOW VOL", "Options cheap, low probability of large moves"
    if vix < 20:
        return "🟢 OPTIMAL", "Normal volatility regime. 60 DTE calls favorable."
    if vix < 25:
        return "🟡 ELEVATED", "Elevated volatility. Options expensive but higher gamma potential"
    return "🔴 HIGH VOL", "High volatility. Options overpriced. Caution with long calls"

def get_earnings_date(ticker):
    try:
        stock = yf.Ticker(ticker)
        cal = stock.calendar
        raw_dates = cal.get("Earnings Date") if isinstance(cal, dict) else (cal.loc["Earnings Date"] if cal is not None and not getattr(cal, "empty", True) and "Earnings Date" in cal.index else None)
        candidates = list(raw_dates) if isinstance(raw_dates, (list, tuple, pd.Series, np.ndarray, pd.Index)) else ([raw_dates] if raw_dates is not None else [])
        if not candidates:
            ed = stock.get_earnings_dates(limit=8)
            if ed is not None and not ed.empty:
                today = datetime.now().date()
                future = [idx.date() for idx in ed.index if idx.date() >= today]
                return min(future) if future else ed.index[0].date()
        today = datetime.now().date()
        parsed = [pd.to_datetime(d, errors="coerce").date() for d in candidates if d is not None and not (isinstance(d, float) and np.isnan(d))]
        parsed = [d for d in parsed if pd.notna(pd.Timestamp(d))]
        if not parsed:
            return None
        future = [d for d in parsed if d >= today]
        return min(future) if future else max(parsed)
    except Exception:
        return None

# ========================
# PHASE 5 & VERDICT HELPERS
# ========================

def calculate_gamma_theta_ratio(gamma, theta):
    if gamma is None or theta is None or theta == 0:
        return 0.0
    try:
        return min(abs(float(gamma) / float(theta)), 3.0)
    except Exception:
        return 0.0

def apply_skew_penalty(ev, skew):
    return ev * 0.85 if skew < -0.05 else (ev * 1.05 if skew > 0.05 else ev)

def calculate_enhanced_cts(delta, p_touch, gamma_theta_ratio, tech_score):
    delta = max(0.0, min(1.0, float(delta or 0.0)))
    p_touch = max(0.0, min(1.0, float(p_touch or 0.0)))
    gt = max(0.0, float(gamma_theta_ratio or 0.0))
    ts = max(0.0, min(3.0, float(tech_score or 0.0)))
    return int((delta * 0.30 + p_touch * 0.30 + min(gt / 2.0, 1.0) * 0.20 + (ts / 3.0) * 0.20) * 100)

def get_best_contract_for_strategy(ticker, profit_target_pct, stop_loss_pct, current_price, min_dte, max_dte, delta_min, delta_max):
    try:
        expiries = list(yf.Ticker(ticker).options)
        if not expiries:
            return None
        today = datetime.now().date()
        valid = [(exp, (pd.to_datetime(exp).date() - today).days) for exp in expiries]
        valid = [(exp, d) for exp, d in valid if min_dte <= d <= max_dte]
        best_contract, best_ev = None, -float('inf')
        for exp_date, days_exp in valid:
            calls_df, puts_df = get_cached_option_chain(ticker, exp_date)
            if calls_df is None or calls_df.empty:
                continue
            t_yrs = days_exp / 365
            for _, row in calls_df.iterrows():
                mid_p = (row['bid'] + row['ask']) / 2 if row['bid'] > 0 else row['lastPrice']
                if mid_p <= 0 or row['impliedVolatility'] <= 0:
                    continue
                d, g, t, v = calculate_greeks(current_price, row['strike'], t_yrs, 0.05, row['impliedVolatility'])
                if delta_min <= d <= delta_max:
                    p_touch = calculate_p_touch(current_price, row['strike'], t_yrs, row['impliedVolatility'])
                    ev_val = (p_touch * (mid_p * (1 + profit_target_pct / 100))) - ((1 - p_touch) * (mid_p * (stop_loss_pct / 100)))
                    try:
                        if puts_df is not None and not puts_df.empty:
                            skew_val, _ = calculate_skew(calls_df, puts_df, current_price, row['strike'])
                            ev_val = apply_skew_penalty(ev_val, skew_val / 100)
                    except Exception:
                        pass
                    gt_ratio = calculate_gamma_theta_ratio(g, t)
                    if ev_val > best_ev:
                        best_ev = ev_val
                        best_contract = {
                            'strike': row['strike'], 'mid': mid_p, 'expiry': exp_date, 'days': days_exp,
                            'delta': d, 'ev': ev_val, 'cts': calculate_enhanced_cts(d, p_touch, gt_ratio, 2),
                            'iv': row['impliedVolatility'], 'gamma': g, 'theta': t, 'gamma_theta_ratio': gt_ratio
                        }
        return best_contract
    except Exception:
        return None

def calculate_strict_verdict(vix, rsi, iv_hv_spread, earnings_days, sentiment_score):
    passed = sum([
        12 <= vix <= 25,
        30 <= rsi <= 70,
        -10 <= iv_hv_spread <= 10,
        earnings_days is None or earnings_days > 7,
        sentiment_score > -0.3,
    ])
    if passed >= 4:
        return "✅ BUY", passed, 72 + passed * 5
    if passed >= 2:
        return "⏳ WAIT", passed, 40 + passed * 10
    return "❌ DROP", passed, 20 + passed * 5

def calculate_weighted_verdict(vix, rsi, iv_hv_spread, sentiment_score, skew, beta):
    vix_s = 100 if 12 <= vix <= 25 else (50 if vix < 12 else max(0, 100 - (vix - 25) * 4))
    rsi_s = 100 if 30 <= rsi <= 70 else max(0, 100 - abs(rsi - (70 if rsi > 70 else 30)) * 3)
    spr_s = 100 if -10 <= iv_hv_spread <= 10 else (0 if iv_hv_spread > 20 else (50 if iv_hv_spread < -20 else 100 - abs(iv_hv_spread) * 2))
    sent_s = max(0, min(100, (sentiment_score + 1) * 50))
    skew_s = 100 if skew > 0 else (60 if skew == 0 else 20)
    beta_s = 100 if 0.8 <= beta <= 1.2 else (70 if 1.2 < beta <= 1.5 else (80 if beta < 0.8 else 40))
    conf = round(vix_s * 0.20 + rsi_s * 0.15 + spr_s * 0.20 + sent_s * 0.20 + skew_s * 0.15 + beta_s * 0.10, 1)
    return ("✅ BUY" if conf >= 65 else ("⏳ WAIT" if conf >= 40 else "❌ DROP")), conf

def calculate_path_expectation(rsi, sentiment_score, atr_trend, vix_trend):
    if rsi > 55 and sentiment_score > 0.3:
        return "🚀 Straight up", "Strong momentum + bullish sentiment"
    if 40 <= rsi <= 55 and sentiment_score > 0:
        return "📉📈 Pullback then rise", "Neutral RSI with positive sentiment - expect dip before breakout"
    if rsi < 40 and sentiment_score < 0:
        return "📉 More downside first", "Weak RSI + bearish sentiment"
    return "📈 Gradual rise", "Mixed signals - expect slower appreciation"

def get_strategy_for_expiry(ticker, expiry, delta_min, delta_max, profit_target_pct, stop_loss_pct, current_price):
    try:
        calls_df, _ = get_cached_option_chain(ticker, expiry)
        if calls_df is None or calls_df.empty:
            return None
        days = (pd.to_datetime(expiry).date() - datetime.now().date()).days
        t_yrs = max(days, 1) / 365
        best_contract, best_ev = None, -float('inf')
        for _, row in calls_df.iterrows():
            mid_p = (row['bid'] + row['ask']) / 2 if row['bid'] > 0 else row['lastPrice']
            if mid_p <= 0 or row['impliedVolatility'] <= 0:
                continue
            d, g, t, v = calculate_greeks(current_price, row['strike'], t_yrs, 0.05, row['impliedVolatility'])
            if delta_min <= d <= delta_max:
                p_touch = calculate_p_touch(current_price, row['strike'], t_yrs, row['impliedVolatility'])
                ev_val = (p_touch * (mid_p * (1 + profit_target_pct / 100))) - ((1 - p_touch) * (mid_p * (stop_loss_pct / 100)))
                if ev_val > best_ev:
                    best_ev = ev_val
                    best_contract = {
                        'strike': row['strike'], 'mid': mid_p, 'delta': d, 'ev': ev_val,
                        'cts': int(((d * 0.4) + (p_touch * 0.4) + (0.5 * 0.2)) * 100),
                        'days': days, 'iv': row['impliedVolatility'], 'gamma': g, 'theta': t,
                        'gamma_theta_ratio': calculate_gamma_theta_ratio(g, t)
                    }
        return best_contract
    except Exception:
        return None

def get_pullback_entry_recommendation(current_price, hist_data, max_pain, rsi, sentiment_score, atr_pct):
    curr_ind, _ = get_technicals(hist_data)
    price_vs_sma20 = ((current_price / curr_ind['sma20']) - 1) * 100
    if price_vs_sma20 > 15:
        trend_factor, max_pb, trend_note = 0.4, 5, "Strong uptrend - limited pullback expected (4-5%)"
    elif price_vs_sma20 > 10:
        trend_factor, max_pb, trend_note = 0.55, 7, "Moderate uptrend - shallow pullback expected (5-7%)"
    elif price_vs_sma20 > 5:
        trend_factor, max_pb, trend_note = 0.7, 9, "Mild uptrend - moderate pullback possible (7-9%)"
    elif price_vs_sma20 < -8:
        trend_factor, max_pb, trend_note = 1.3, 15, "Downtrend - deeper pullback possible"
    else:
        trend_factor, max_pb, trend_note = 1.0, 10, "Normal range"
    bb_entry = curr_ind['sma20'] if price_vs_sma20 > 10 else curr_ind['lower']
    sma_entry = curr_ind['sma20']
    mp_entry = max_pain if max_pain and max_pain < current_price else None
    atr_entry = current_price * (1 - (atr_pct * trend_factor) / 100)
    entries = [atr_entry, bb_entry, sma_entry]
    weights = [0.35 if rsi < 45 else 0.25, 0.35, 0.3 if price_vs_sma20 > 10 else 0.2]
    if mp_entry:
        entries.append(mp_entry)
        weights.append(0.2)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]
    weighted = sum(e * w for e, w in zip(entries, weights))
    adj, sent_text = (0.98, "Strongly Bullish") if sentiment_score > 0.5 else ((0.96, "Bullish") if sentiment_score > 0.2 else ((0.94, "Leaning Bullish") if sentiment_score > 0 else (0.91, "Neutral")))
    final_entry = weighted * adj
    pb_pct = ((current_price - final_entry) / current_price) * 100
    if pb_pct > max_pb:
        final_entry, pb_pct = current_price * (1 - max_pb / 100), max_pb
    min_entry = curr_ind['sma20'] * 0.92
    if final_entry < min_entry:
        final_entry, pb_pct = min_entry, ((current_price - min_entry) / current_price) * 100
    days = 1 if rsi > 65 else (2 if rsi > 55 else (3 if rsi > 45 else (4 if rsi > 35 else 5)))
    return {
        'estimated_entry': round(final_entry, 2),
        'entry_range': {'aggressive': round(final_entry * 0.98, 2), 'conservative': round(final_entry * 1.02, 2), 'optimal': round(final_entry, 2)},
        'support_levels': {'first_support': round(sma_entry, 2), 'second_support': round(curr_ind['lower'], 2), 'deep_support': round(mp_entry, 2) if mp_entry else round(curr_ind['lower'] * 0.97, 2)},
        'estimated_pullback_pct': round(pb_pct, 1),
        'estimated_days_to_pullback': days,
        'sentiment_text': sent_text,
        'trend_note': trend_note,
        'current_price': current_price,
    }

# ========================
# GROQ & NEWS FUNCTIONS
# ========================

def call_groq_with_retry(client, prompt, max_retries=2, base_delay=2):
    models = ["openai/gpt-oss-120b", "qwen/qwen3.6-27b", "groq/compound", "openai/gpt-oss-20b"]
    for model in models:
        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    messages=[{"role": "system", "content": "You are a financial analyst specializing in stock market news summarization."}, {"role": "user", "content": prompt}],
                    model=model, max_tokens=600, temperature=0.3,
                )
                return resp.choices[0].message.content
            except Exception as e:
                err = str(e)
                if "404" in err or "model" in err.lower():
                    break
                if "429" in err or "rate limit" in err.lower():
                    if attempt < max_retries - 1:
                        time.sleep(base_delay * (2 ** attempt))
                        continue
                    break
                break
    return None

def fetch_news_finnhub(ticker):
    api_key = st.secrets.get("FINNHUB_API_KEY")
    if not api_key:
        return None
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        resp = requests.get("https://finnhub.io/api/v1/company-news", params={'symbol': ticker, 'from': start_date.strftime('%Y-%m-%d'), 'to': end_date.strftime('%Y-%m-%d'), 'token': api_key})
        if resp.status_code != 200:
            return None
        articles = resp.json() or []
        return [{'title': i.get('headline', 'No title'), 'link': i.get('url', '#'), 'publisher': i.get('source', 'Unknown'), 'datetime': datetime.fromtimestamp(i.get('datetime', 0)).strftime('%Y-%m-%d %H:%M'), 'summary': i.get('summary', '')[:200]} for i in articles[:8]]
    except Exception:
        return None

def get_ai_research(ticker):
    groq_api_key = st.secrets.get("GROQ_API_KEY")
    cache_key = f"news_sentiment_{ticker}"
    cached = st.session_state.ai_cache.get(cache_key)
    if cached:
        return cached
    articles = fetch_news_finnhub(ticker)
    if not articles:
        return f"ℹ️ No recent news found for {ticker}"
    price = get_cached_current_price(ticker)
    news_text = "\n\n".join(f"**News {i+1}** ({a['publisher']}, {a['datetime']})\nTitle: {a['title']}\nSummary: {a['summary']}" for i, a in enumerate(articles))
    prompt = f'Analyze news for {ticker}{f" at ${price:.2f}" if price else ""}:\n{news_text}\nReturn ONLY valid JSON: {{"sentiment_score": float, "sentiment_label": "Bullish|Neutral|Bearish", "catalyst": str|null, "catalyst_impact": "High|Medium|Low|null", "key_themes": [str], "summary": str, "risk_adjustment": int}}'
    sentiment_data = {"sentiment_score": 0.0, "sentiment_label": "Neutral", "risk_adjustment": 0}
    result = f"### 📰 Recent News for {ticker}\n\n" + "".join(f"**{i+1}. {a['title']}**  \n📌 {a['publisher']} | 🕐 {a['datetime']}\n\n" for i, a in enumerate(articles[:5]))
    if groq_api_key:
        resp_text = call_groq_with_retry(Groq(api_key=groq_api_key), prompt)
        if resp_text:
            import json as json_lib
            try:
                s, e = resp_text.find('{'), resp_text.rfind('}') + 1
                if s != -1 and e > s:
                    sentiment_data = json_lib.loads(resp_text[s:e])
            except Exception:
                pass
            score = sentiment_data.get('sentiment_score', 0)
            icon = "🟢" if score > 0.3 else ("🔴" if score < -0.3 else "⚪")
            themes = "".join(f"- {t}\n" for t in sentiment_data.get('key_themes', [])[:3])
            cat = f"\n**📅 Catalyst Detected:** {sentiment_data['catalyst']} ({sentiment_data.get('catalyst_impact', 'Medium')})\n" if sentiment_data.get('catalyst') else ""
            result = f"### 🤖 AI Sentiment Analysis for {ticker}\n\n{icon} **Sentiment Score:** {score:.2f} ({sentiment_data.get('sentiment_label', 'Neutral')})\n\n**Key Themes:**\n{themes}{cat}\n**📝 Summary:** {sentiment_data.get('summary', 'No summary available')}\n\n---\n" + result
    st.session_state.ai_cache.set(cache_key, result)
    st.session_state.current_sentiment = sentiment_data
    return result

def get_ai_chat_response(ticker, user_question, chat_history, stock_metrics):
    ctx = "\n".join(f"- {k}: {v}" for k, v in stock_metrics.items() if v is not None)
    hist = "\n".join(f"{'User' if m['role'] == 'user' else 'AI'}: {m['content']}" for m in chat_history[-5:])
    prompt = f"You are a professional options trader. Data for {ticker}:\n{ctx}\nHistory:\n{hist}\nQuestion: {user_question}\nRespond concisely in 2-4 paragraphs."
    groq_api_key = st.secrets.get("GROQ_API_KEY")
    if not groq_api_key:
        return "⚠️ Groq API key not configured."
    return call_groq_with_retry(Groq(api_key=groq_api_key), prompt) or "⚠️ AI response temporarily unavailable."

# ========================
# CORE MATH & TECHNICALS
# ========================

def calculate_greeks(S, K, T, r, sigma, type="call"):
    if T <= 0 or sigma <= 0 or S <= 0:
        return 0.0, 0.0, 0.0, 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    delta = norm.cdf(d1) if type == "call" else norm.cdf(d1) - 1
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    theta = ((- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365) if type == "call" else ((- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365)
    vega = (S * norm.pdf(d1) * np.sqrt(T)) / 100
    return round(delta, 3), round(gamma, 4), round(theta, 3), round(vega, 3)

def calculate_p_touch(S, K, T, sigma):
    if T <= 0 or sigma <= 0 or S <= 0:
        return 0.0
    d1 = (np.log(S / K) + (0.05 + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    p_itm = norm.cdf(d1) if S < K else 1.0 - norm.cdf(d1)
    return round(min(p_itm * 2.0, 0.99), 3)

def get_technicals(df):
    df['ema8'] = df['Close'].ewm(span=8, adjust=False).mean()
    df['ema20'] = df['Close'].ewm(span=20, adjust=False).mean()
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['hist'] = df['macd'] - df['signal']
    df['sma20'] = df['Close'].rolling(window=20).mean()
    df['std20'] = df['Close'].rolling(window=20).std()
    df['upper'] = df['sma20'] + (df['std20'] * 2)
    df['lower'] = df['sma20'] - (df['std20'] * 2)
    return df.iloc[-1], df.iloc[-2]

# --- SESSION STATE ---
state_keys = {
    'price': None, 'trend': None, 'sma20': 0, 'pct_change': 0, 'stock_name': None,
    'expiries': [], 'current_ticker': "", 'credits_used': 0, 'ai_brief': "",
    'last_refresh': "Never", 'hist_data': pd.DataFrame(), 'global_conservative': None,
    'global_aggressive': None, 'global_speculative': None, 'ai_cache': None,
    'profit_target_pct': 100, 'stop_loss_pct': 30, 'current_sentiment': None,
    'active_tab': 0, 'last_ai_refresh': None, 'chat_history': [],
    'initial_ai_message_sent': False, 'last_selected_expiry': None
}
for k, v in state_keys.items():
    if k not in st.session_state:
        st.session_state[k] = v
if st.session_state.ai_cache is None:
    st.session_state.ai_cache = SimpleCache()

# --- SIDEBAR ---
with st.sidebar:
    st.header("🎮 Control Center")
    st.divider()
    st.subheader("🔍 Analysis")
    ticker_input = st.text_input("Ticker:", "SHOP").upper()
    fetch_btn = st.button("🚀 Analyze Options Structure", use_container_width=True)
    st.divider()
    st.subheader("🧪 Exit & Hold Adjuster")
    profit_target_pct = st.slider("Target Option Profit Booking (%)", 10, 150, 100, step=5)
    stop_loss_pct = st.slider("Max Stop Loss (%)", 10, 100, 30, step=5)
    st.session_state.profit_target_pct = profit_target_pct
    st.session_state.stop_loss_pct = stop_loss_pct
    st.divider()
    st.subheader("💵 Weekly Plan ($1,000)")
    weekly_budget = st.number_input("Weekly Budget ($)", min_value=100.0, max_value=100000.0, value=1000.0, step=100.0)
    max_positions_per_week = st.slider("Max Positions / Week", 1, 5, 2)
    enable_bounce_buy = st.checkbox("Opt-in BOUNCE_BUY (Relief)", value=False)
    bounce_target_mult = st.slider("BOUNCE Target Mult", 0.50, 1.25, 0.75, step=0.05)
    bounce_size_mult = st.slider("BOUNCE Size Mult", 0.25, 1.00, 0.50, step=0.05)

    proxy_mode_val, _ = resolve_run_mode(
        sentiment_data=st.session_state.current_sentiment,
        has_live_feeds=st.session_state.current_sentiment is not None,
    )
    cfg = AnalyzerConfig(
        enable_bounce_buy=enable_bounce_buy, bounce_target_mult=bounce_target_mult,
        bounce_size_mult=bounce_size_mult, weekly_budget=weekly_budget,
        max_positions_per_week=max_positions_per_week, proxy_mode=proxy_mode_val,
    )
    st.divider()
    if st.session_state.expiries:
        st.subheader("🔍 Workspace Adjuster")
        idx = st.session_state.expiries.index(st.session_state.last_selected_expiry) if st.session_state.last_selected_expiry in st.session_state.expiries else 0
        expiry = st.selectbox("Select Expiry for Analysis Tabs:", st.session_state.expiries, index=idx)
        if expiry != st.session_state.get('last_selected_expiry'):
            st.session_state.last_selected_expiry = expiry
            st.rerun()
    st.divider()
    if st.button("🗑️ Clear Cache", use_container_width=True):
        st.cache_data.clear()
        for k in ['expiries', 'last_selected_expiry', 'price', 'hist_data', 'stock_name', 'trend', 'pct_change', 'tech_score', 'verdict_reasons', 'global_conservative', 'global_aggressive', 'global_speculative', 'data_fetched']:
            st.session_state.pop(k, None)
        st.rerun()

if fetch_btn:
    st.session_state.current_ticker = ticker_input
    st.session_state.ai_brief = ""
    st.session_state.global_conservative = st.session_state.global_aggressive = st.session_state.global_speculative = None
    st.session_state.last_selected_expiry = None
    st.session_state.data_fetched = True
    st.session_state.chat_history = []
    st.session_state.initial_ai_message_sent = False
    try:
        hist = get_cached_stock_history(ticker_input, "1y")
        if hist is None or hist.empty or 'Close' not in hist.columns:
            st.error(f"❌ No valid history found for {ticker_input}")
            st.session_state.price = None
        else:
            st.session_state.hist_data = hist
            price = get_cached_current_price(ticker_input)
            if price is None or pd.isna(price):
                price = float(hist['Close'].iloc[-1]) if not hist['Close'].isna().all() else None
            st.session_state.price = float(price) if price is not None else None
            info = get_cached_stock_info(ticker_input)
            st.session_state.stock_name = info.get('longName', ticker_input) if info else ticker_input
            expiries = list(yf.Ticker(ticker_input).options)
            st.session_state.expiries = expiries
            today = datetime.now().date()
            if expiries:
                st.session_state.last_selected_expiry = min(expiries, key=lambda exp: abs((pd.to_datetime(exp).date() - today).days - 90))
            sma20_val = hist['Close'].rolling(window=20).mean().iloc[-1]
            st.session_state.trend = "Bullish" if st.session_state.price > sma20_val else "Bearish"
            st.session_state.pct_change = ((st.session_state.price / hist['Close'].iloc[-20]) - 1) * 100
            curr_i, prev_i = get_technicals(hist.copy())
            st.session_state.tech_score = int(curr_i['ema8'] > curr_i['ema20']) + int(curr_i['hist'] > prev_i['hist']) + int(st.session_state.price > sma20_val)
            st.session_state.global_conservative = get_best_contract_for_strategy(ticker_input, profit_target_pct, stop_loss_pct, st.session_state.price, 60, 365, 0.50, 0.60)
            st.session_state.global_aggressive = get_best_contract_for_strategy(ticker_input, profit_target_pct, stop_loss_pct, st.session_state.price, 30, 45, 0.40, 0.49)
            st.session_state.global_speculative = get_best_contract_for_strategy(ticker_input, profit_target_pct, stop_loss_pct, st.session_state.price, 15, 30, 0.30, 0.39)
            vix_v = get_vix()
            _, atr_pct_s = calculate_atr(hist)
            st.session_state.saved_rsi = calculate_rsi(hist)
            st.session_state.saved_atr_pct = atr_pct_s
            st.session_state.saved_vix = vix_v
            s_data = getattr(st.session_state, 'current_sentiment', None)
            st.session_state.saved_sentiment_score = s_data.get('sentiment_score', 0) if s_data else 0
            p_icon, p_text = calculate_path_expectation(st.session_state.saved_rsi, st.session_state.saved_sentiment_score, atr_pct_s > 1.5, vix_v > 20)
            st.session_state.saved_path_icon, st.session_state.saved_path_text = p_icon, p_text
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
    st.rerun()

import os as _os, sys as _sys
_APP_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _APP_DIR not in _sys.path:
    _sys.path.insert(0, _APP_DIR)

try:
    from analysis_engine import get_trading_recommendation, resolve_run_mode
except Exception as _ae_err:
    def get_trading_recommendation(data, cfg: AnalyzerConfig = AnalyzerConfig()):
        raise RuntimeError(f"analysis_engine.get_trading_recommendation failed to import ({_ae_err}).") from _ae_err

t_dashboard, t_analysis, t_quant, t_tech, t_ai, t_edu = st.tabs([
    "📊 Dashboard", "🔬 Analysis", "🔬 Quant Analytics", "📊 Technical", "🤖 AI Research", "📖 Strategy Guide"
])

with t_dashboard:
    mode_label = "PROXY_MODE (Neutral sentiment/PCR defaults)" if cfg.proxy_mode else "LIVE_CATALYSTS"
    st.caption(f"Run Mode: **{mode_label}** | BOUNCE_BUY: **{'ON' if cfg.enable_bounce_buy else 'OFF'}** | Exit alarms required before entry.")
    if st.session_state.price and st.session_state.expiries:
        S = st.session_state.price
        hist_data = st.session_state.hist_data
        st.header(f"📊 Trading Dashboard - {st.session_state.stock_name} ({st.session_state.current_ticker})")
        c_p, c_t = st.columns(2)
        c_p.metric("Current Underlying Price", f"${S:.2f}")
        c_t.metric("20-Day Baseline Trend", st.session_state.trend, f"{st.session_state.pct_change:.1f}%")
        st.divider()

        vix = get_vix()
        atr_val, atr_pct = calculate_atr(hist_data)
        rsi_val = calculate_rsi(hist_data)
        hv_val = calculate_hv(hist_data)
        sentiment_data = getattr(st.session_state, 'current_sentiment', None)
        sentiment_score = sentiment_data.get('sentiment_score', 0) if sentiment_data else 0
        current_expiry = st.session_state.last_selected_expiry or st.session_state.expiries[0]

        try:
            from analysis_engine import fetch_options_metrics as _ae_fetch_options_metrics
            _opt_metrics = _ae_fetch_options_metrics(st.session_state.current_ticker, S, hv20_pct=hv_val, expiry=current_expiry) or {}
        except Exception:
            _opt_metrics = {}
        current_iv = float(_opt_metrics.get("atm_iv") or 0.35)
        iv_hv_spread = float(_opt_metrics["iv_hv_spread"]) if _opt_metrics.get("iv_hv_spread") is not None else calculate_iv_hv_spread(current_iv, hv_val)[0]
        pc_ratio = float(_opt_metrics["pcr"]) if _opt_metrics.get("pcr") is not None else 0.5

        curr, _ = get_technicals(hist_data.copy())
        ema_status = "Bullish Cross" if curr['ema8'] > curr['ema20'] else "Bearish Separation"
        beta, _ = calculate_beta(st.session_state.current_ticker)
        calls_df, puts_df = get_cached_option_chain(st.session_state.current_ticker, current_expiry)
        skew, _ = calculate_skew(calls_df, puts_df, S) if (calls_df is not None and not calls_df.empty) else (0.0, "N/A")
        earnings_date = get_earnings_date(st.session_state.current_ticker)
        days_to_earnings = (earnings_date - datetime.now().date()).days if earnings_date else None
        economic_events = get_economic_events(days_ahead=10)
        upcoming_earnings = get_upcoming_earnings(st.session_state.current_ticker, days_ahead=10)
        weighted_verdict, weighted_confidence = calculate_weighted_verdict(vix, rsi_val, iv_hv_spread, sentiment_score, skew, beta)
        bollinger_pos = ((S - curr['lower']) / (curr['upper'] - curr['lower'])) * 100 if (curr['upper'] - curr['lower']) else 50

        st.subheader("📅 Upcoming Events (Next 10 Days)")
        for event in economic_events[:8]:
            impact = event.get('impact', 'Low')
            days_until = event.get('days_until', 0)
            icon = "🔴" if impact == 'High' else ("🟡" if impact == 'Medium' else "🟢")
            bg = "rgba(220, 53, 69, 0.1)" if impact == 'High' else ("rgba(255, 193, 7, 0.1)" if impact == 'Medium' else "rgba(40, 167, 69, 0.1)")
            border = '#dc3545' if impact == 'High' else ('#ffc107' if impact == 'Medium' else '#28a745')
            days_text = "TODAY" if days_until == 0 else f"{days_until} days"
            ev_name = event.get("event", "Unknown Event")
            st.markdown(
                f'<div style="border-left: 4px solid {border}; padding: 8px 12px; margin: 4px 0; background-color: {bg}; border-radius: 4px;">'
                f'<span style="font-weight:600;">{icon} {ev_name}</span>'
                f'<span style="margin-left: 15px; font-size:0.85rem; opacity:0.8;">📅 {days_text}</span>'
                f'<span style="margin-left: 10px; font-size:0.8rem; background: rgba(0,0,0,0.1); padding: 0 8px; border-radius: 10px;">{impact} Impact</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        _close_s = hist_data['Close'].dropna()
        sma_200 = float(_close_s.rolling(200, min_periods=200).mean().iloc[-1]) if len(_close_s) >= 200 else None
        above_sma_200 = (S > sma_200) if sma_200 is not None else None
        dist_sma_200_pct = round(((S - sma_200) / sma_200) * 100.0, 2) if sma_200 else None
        _high_52w = float(hist_data['High'].tail(252).max()) if 'High' in hist_data else S
        _dist_high_52w_pct = round(((_high_52w - S) / _high_52w) * -100.0, 2) if _high_52w else None
        _vol_20_avg = float(hist_data['Volume'].tail(20).mean()) if 'Volume' in hist_data else 0.0
        vol_ratio_20d = round(float(hist_data['Volume'].iloc[-1]) / _vol_20_avg, 2) if _vol_20_avg > 0 else None
        extended_no_vol_confirm = bool(above_sma_200 and _dist_high_52w_pct is not None and _dist_high_52w_pct >= -3.0 and (vol_ratio_20d is None or vol_ratio_20d < 1.15))
        gate_status = "BELOW_200SMA" if above_sma_200 is False else ("INSUFFICIENT_DATA" if sma_200 is None else ("WAIT_FOR_CONFIRMATION" if extended_no_vol_confirm else "PASS"))

        decision_data = {
            'price': S, 'rsi': rsi_val, 'iv_hv_spread': iv_hv_spread, 'pcr': pc_ratio,
            'beta': beta, 'ema_status': ema_status, 'bollinger_pos': bollinger_pos,
            'term_structure': "Neutral", 'market_verdict': weighted_verdict, 'market_confidence': weighted_confidence,
            'vix': vix, 'atr_pct': atr_pct, 'economic_events': economic_events, 'upcoming_earnings': upcoming_earnings,
            'sma_200': round(sma_200, 2) if sma_200 is not None else None, 'above_sma_200': above_sma_200,
            'dist_sma_200_pct': dist_sma_200_pct, 'vol_ratio_20d': vol_ratio_20d,
            'extended_no_vol_confirm': extended_no_vol_confirm, 'gate_status': gate_status,
        }
        decision = apply_two_key_gate_alignment(
            decision=get_trading_recommendation(decision_data, cfg),
            decision_data=decision_data, cfg=cfg, gate_status=gate_status,
            ema_status=ema_status, sentiment_data=sentiment_data, sentiment_score=sentiment_score, spot_price=S,
        )
        st.metric("Recommendation", decision["recommendation"], delta=f"${decision['alloc_usd']:.2f}")
        st.caption(f"Gate Reason: {decision.get('gate_reason', '')}")
    else:
        st.info("👈 Analyze a ticker to see the Dashboard")

with t_analysis:
    if st.session_state.price and st.session_state.expiries:
        S = st.session_state.price
        st.header(f"🔬 Analysis - {st.session_state.stock_name} ({st.session_state.current_ticker})")
        sub_tabs = st.tabs(["🛡️ Conservative", "⚡ Aggressive", "🎰 Speculative"])

        def process_tier_strategy_in_analysis(tab_component, delta_min, delta_max, tier_label, tech_score):
            with tab_component:
                current_expiry = st.session_state.last_selected_expiry or st.session_state.expiries[0]
                days_to_expiry = max((pd.to_datetime(current_expiry).date() - datetime.now().date()).days, 1)
                T_years = days_to_expiry / 365
                calls_df, puts_df = get_cached_option_chain(st.session_state.current_ticker, current_expiry)
                if calls_df is None or calls_df.empty:
                    st.warning("Option chain data unavailable.")
                    return
                all_contracts, tier_contracts = [], []
                for _, row in calls_df.iterrows():
                    mid = (row['bid'] + row['ask']) / 2 if row['bid'] > 0 else row['lastPrice']
                    if mid <= 0 or row['impliedVolatility'] <= 0:
                        continue
                    vol = row.get('volume', 0) or 0
                    oi = row.get('openInterest', 0) or 0
                    bid, ask = row.get('bid', 0) or 0, row.get('ask', 0) or 0
                    spread = (ask - bid) if (ask > 0 and bid > 0) else 0
                    spread_pct = (spread / mid) * 100 if mid > 0 else 100
                    d, g, t, v = calculate_greeks(S, row['strike'], T_years, 0.05, row['impliedVolatility'])
                    p_touch = calculate_p_touch(S, row['strike'], T_years, row['impliedVolatility'])
                    ev = (p_touch * mid * (1 + profit_target_pct / 100)) - ((1 - p_touch) * mid * (stop_loss_pct / 100))
                    try:
                        if puts_df is not None and not puts_df.empty:
                            skew_val, _ = calculate_skew(calls_df, puts_df, S, row['strike'])
                            ev = apply_skew_penalty(ev, skew_val / 100)
                    except Exception:
                        pass
                    gt_ratio = calculate_gamma_theta_ratio(g, t)
                    liq = "🔴 EXTREMELY ILLIQUID" if vol < 10 else ("🟠 LOW LIQUIDITY" if vol < 50 else ("🟡 MODERATE LIQUIDITY" if vol < 200 else "🟢 HIGHLY LIQUID"))
                    item = {
                        'strike': row['strike'], 'mid': mid, 'delta': d, 'theta': t, 'gamma': g, 'vega': v,
                        'iv': row['impliedVolatility'], 'p_touch': p_touch, 'ev': ev,
                        'cts': calculate_enhanced_cts(d, p_touch, gt_ratio, tech_score),
                        'symbol': row['contractSymbol'], 'volume': vol, 'open_interest': oi,
                        'bid': bid, 'ask': ask, 'spread': spread, 'spread_pct': spread_pct,
                        'liquidity_status': liq, 'gamma_theta_ratio': gt_ratio
                    }
                    all_contracts.append(item)
                    if delta_min <= d <= delta_max:
                        tier_contracts.append(item)
                if not all_contracts:
                    st.warning("No valid contracts in chain.")
                    return
                best = max(tier_contracts, key=lambda x: x['ev']) if tier_contracts else min(all_contracts, key=lambda x: abs(x['delta'] - (delta_min + delta_max) / 2))
                st.markdown(f"### ⭐ Recommended {tier_label} Strike: **${best['strike']:.2f} Call** ({best['cts']}/100 CTS)")
                st.dataframe(pd.DataFrame(all_contracts)[['strike', 'mid', 'delta', 'p_touch', 'ev', 'cts', 'volume', 'open_interest', 'spread_pct', 'liquidity_status']], use_container_width=True)

        ts = st.session_state.get('tech_score', 0)
        process_tier_strategy_in_analysis(sub_tabs[0], 0.50, 0.60, "Conservative", ts)
        process_tier_strategy_in_analysis(sub_tabs[1], 0.40, 0.49, "Aggressive", ts)
        process_tier_strategy_in_analysis(sub_tabs[2], 0.30, 0.39, "Speculative", ts)
    else:
        st.info("👈 Analyze a ticker to see strategy analysis.")

with t_quant:
    if st.session_state.price and st.session_state.expiries:
        S = st.session_state.price
        exp = st.session_state.last_selected_expiry or st.session_state.expiries[0]
        calls_df, puts_df = get_cached_option_chain(st.session_state.current_ticker, exp)
        if calls_df is not None and not calls_df.empty:
            pc_ratio, pc_sent, pc_interp, cv, pv = calculate_put_call_ratio(st.session_state.current_ticker, exp)
            beta, beta_interp = calculate_beta(st.session_state.current_ticker)
            hv = calculate_hv(st.session_state.hist_data)
            atm_row = calls_df.iloc[(calls_df['strike'] - S).abs().argsort()[:1]].iloc[0]
            spread, spread_status = calculate_iv_hv_spread(atm_row['impliedVolatility'], hv)
            skew, skew_status = calculate_skew(calls_df, puts_df, S, atm_row['strike'])
            term_data, term_struct = calculate_term_structure(st.session_state.current_ticker, st.session_state.expiries)
            max_pain = calculate_max_pain(calls_df, puts_df, sorted(calls_df['strike'].unique()))
            c1, c2, c3 = st.columns(3)
            c1.metric("Put/Call Ratio", f"{pc_ratio:.2f}" if pc_ratio else "N/A", delta=pc_sent or "")
            c2.metric("Beta (vs SPY)", f"{beta:.2f}", delta=beta_interp[:24])
            c3.metric("IV - HV Spread", f"{spread:.1f}%", delta=spread_status)
            st.metric("Put/Call Skew", f"{skew:.1f}%", delta=skew_status)
            if max_pain:
                st.metric("Max Pain Strike", f"${max_pain:.2f}")
            if term_data:
                st.metric("Term Structure", term_struct)
                st.line_chart(pd.DataFrame(term_data).set_index('days')['iv'])
        else:
            st.warning("Option chain data unavailable.")
    else:
        st.info("👈 Analyze a ticker to see quant analytics.")

with t_tech:
    if st.session_state.price and not st.session_state.hist_data.empty:
        S = st.session_state.price
        atr_val, atr_pct = calculate_atr(st.session_state.hist_data)
        rsi_val = calculate_rsi(st.session_state.hist_data)
        hv_val = calculate_hv(st.session_state.hist_data)
        curr, prev = get_technicals(st.session_state.hist_data.copy())
        c1, c2, c3 = st.columns(3)
        c1.metric("ATR (14d)", f"${atr_val:.2f}", delta=f"{atr_pct:.1f}%")
        c2.metric("RSI (14d)", f"{rsi_val:.1f}")
        c3.metric("HV (20d)", f"{hv_val:.1f}%")
        st.line_chart(st.session_state.hist_data[['Close', 'ema8', 'ema20']].dropna() if {'ema8', 'ema20'}.issubset(st.session_state.hist_data.columns) else st.session_state.hist_data[['Close']])
    else:
        st.info("👈 Analyze a ticker to see technical analysis.")

with t_ai:
    if st.session_state.current_ticker:
        st.header("🤖 AI Research")
        if st.button("📰 Fetch Sentiment & News", use_container_width=True):
            with st.spinner("Analyzing news..."):
                st.session_state.ai_brief = get_ai_research(st.session_state.current_ticker)
        if st.session_state.ai_brief:
            st.markdown(st.session_state.ai_brief)
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        q = st.chat_input("Ask a follow-up question about this stock or options...")
        if q:
            st.session_state.chat_history.append({"role": "user", "content": q})
            ans = get_ai_chat_response(st.session_state.current_ticker, q, st.session_state.chat_history, {"Price": st.session_state.price})
            st.session_state.chat_history.append({"role": "assistant", "content": ans})
            st.rerun()
    else:
        st.info("👈 Analyze a ticker to get AI research and chat.")

with t_edu:
    st.header("📖 Strategy Guide & Indicator Dictionary")
    st.markdown("""
    | Strategy | Optimal DTE | Delta Range | Goal |
    | --- | --- | --- | --- |
    | **Conservative** | 60+ DTE | 0.50 - 0.60 | Higher probability, slower returns |
    | **Aggressive** | 30 - 45 DTE | 0.40 - 0.49 | Balanced gamma / 5-day targets |
    | **Speculative** | 15 - 30 DTE | 0.30 - 0.39 | Fastest gamma, highest risk |
    """)
