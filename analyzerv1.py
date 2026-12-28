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
        
        # Validate the data
        if hist is None or hist.empty:
            return pd.DataFrame()
        
        if 'Close' not in hist.columns:
            return pd.DataFrame()
        
        # Check if all Close values are NaN
        if hist['Close'].isna().all():
            return pd.DataFrame()
        
        return hist
    except Exception as e:
        return pd.DataFrame()

@st.cache_data(ttl=300, show_spinner=False)
def get_cached_stock_info(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = dict(stock.info)
        return info
    except Exception as e:
        st.error(f"Error fetching stock info: {str(e)}")
        return None

@st.cache_data(ttl=60, show_spinner=False)
def get_cached_current_price(ticker):
    """Get current price with multiple fallback methods"""
    try:
        stock = yf.Ticker(ticker)
        
        # Method 1: Get from 1-day history
        hist = stock.history(period="1d")
        if not hist.empty and 'Close' in hist.columns:
            close_val = hist['Close'].iloc[-1]
            if pd.notna(close_val):
                return float(close_val)
        
        # Method 2: Get from 5-day history (if 1-day failed)
        hist_5d = stock.history(period="5d")
        if not hist_5d.empty and 'Close' in hist_5d.columns:
            close_val = hist_5d['Close'].iloc[-1]
            if pd.notna(close_val):
                return float(close_val)
        
        # Method 3: Get from info
        info = stock.info
        if info:
            for key in ['regularMarketPrice', 'currentPrice', 'lastClose', 'previousClose']:
                if key in info and info[key] is not None:
                    val = info[key]
                    if isinstance(val, (int, float)) and pd.notna(val):
                        return float(val)
        
        return None
    except Exception as e:
        return None

# ========================
# ADVANCED QUANT FUNCTIONS
# ========================

def calculate_atr(df, period=14):
    try:
        high, low, close = df['High'], df['Low'], df['Close']
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        last_atr = atr.iloc[-1]
        last_close = close.iloc[-1]
        if pd.notna(last_atr) and pd.notna(last_close) and last_close > 0:
            atr_pct = (last_atr / last_close) * 100
            return round(last_atr, 2), round(atr_pct, 1)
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
        last_rsi = rsi.iloc[-1]
        if pd.notna(last_rsi):
            return round(last_rsi, 1)
        return 50.0
    except Exception:
        return 50.0

def calculate_hv(df, period=20):
    try:
        returns = np.log(df['Close'] / df['Close'].shift(1))
        hv = returns.rolling(window=period).std() * np.sqrt(252)
        last_hv = hv.iloc[-1]
        if pd.notna(last_hv):
            return round(last_hv * 100, 1)
        return 0.0
    except Exception:
        return 0.0

def calculate_dynamic_targets(stock_price, option_price, delta, gamma, theta, days=5, target_gain_pct=0.50):
    try:
        target_option = option_price * (1 + target_gain_pct)
        target_gain = target_option - option_price
        
        a = 0.5 * gamma
        b = delta
        c = (theta * days) - target_gain
        
        if a != 0:
            discriminant = b**2 - 4*a*c
            if discriminant >= 0:
                delta_S = (-b + np.sqrt(discriminant)) / (2*a)
                target_stock = stock_price + delta_S
            else:
                target_stock = stock_price + (target_gain / delta) if delta > 0 else stock_price * 1.05
        else:
            target_stock = stock_price + (target_gain / delta) if delta > 0 else stock_price * 1.05
        
        stop_option = option_price * 0.75
        stop_gain = stop_option - option_price
        c_stop = (theta * days) - stop_gain
        
        if a != 0:
            disc_stop = b**2 - 4*a*c_stop
            if disc_stop >= 0:
                delta_S_stop = (-b + np.sqrt(disc_stop)) / (2*a)
                stop_stock = stock_price + delta_S_stop
            else:
                stop_stock = stock_price * 0.97
        else:
            stop_stock = stock_price + (stop_gain / delta) if delta > 0 else stock_price * 0.97
        
        return max(target_stock, stock_price * 1.01), max(stop_stock, stock_price * 0.90)
    except Exception:
        return stock_price * 1.05, stock_price * 0.95

# ========================
# NEW FORECASTING FUNCTIONS (Phase 5.5)
# ========================

def forecast_5day_price(current_option_price, stock_price, strike, delta, gamma, theta, vega, current_iv, forecast_iv_change=0, days=5, expected_stock_move_pct=0.03):
    """
    Calculate expected option price in 5 days using proper options math.
    """
    try:
        # Theta decay (daily decay over 5 days)
        theta_decay = abs(theta) * days
        
        # IV impact (if volatility changes)
        iv_impact = vega * forecast_iv_change
        
        # ========== CORRECT LEVERAGE CALCULATION ==========
        if current_option_price > 0 and stock_price > 0:
            actual_leverage = delta * (stock_price / current_option_price)
            actual_leverage = min(max(actual_leverage, 2.0), 30.0)
        else:
            actual_leverage = 8.0
        
        # FIX: Convert percentage to decimal correctly
        # expected_stock_move_pct is already a decimal (0.03 = 3%)
        expected_stock_move_decimal = expected_stock_move_pct  # Keep as is (0.03)
        
        # Expected option percentage move (as decimal, e.g., 0.117 for 11.7%)
        expected_option_move_decimal = actual_leverage * expected_stock_move_decimal
        
        # Convert to percentage for display (multiply by 100)
        expected_option_move_pct_display = expected_option_move_decimal * 100
        
        # Dollar move
        expected_dollar_move = current_option_price * expected_option_move_decimal
        
        # Gamma convexity
        try:
            moneyness = stock_price / strike if strike > 0 else 1.0
            if moneyness > 0.95:
                gamma_boost = 1.0 + (gamma * stock_price)
                gamma_boost = min(max(gamma_boost, 1.1), 1.5)
            else:
                gamma_boost = 1.1
        except:
            gamma_boost = 1.2
        
        expected_price_change = expected_dollar_move * gamma_boost
        
        # Total expected price
        expected_price = current_option_price - theta_decay + iv_impact + expected_price_change
        expected_price = max(expected_price, 0.05)
        
        # 80% confidence bounds
        uncertainty_factor = abs(expected_price_change) * 0.8
        price_upper = expected_price + uncertainty_factor
        price_lower = max(expected_price - uncertainty_factor, 0.05)
        
        return (round(expected_price, 3), round(price_upper, 3), round(price_lower, 3), 
                round(theta_decay, 3), round(iv_impact, 3), round(actual_leverage, 1))
    except Exception as e:
        return current_option_price, current_option_price, current_option_price, 0, 0, 0

def probability_hit_target(current_option_price, target_price, days, option_iv, num_sims=500):
    """
    Calculate probability of hitting profit target using OPTION implied volatility.
    """
    try:
        # If target is below current price, you've already hit it!
        if target_price <= current_option_price:
            return 0.95  # 95% chance to stay above target (already there)
        
        # Daily option volatility from IV
        daily_vol = option_iv / np.sqrt(252)
        
        # Expected drift (slight bullish bias for calls)
        drift = 0.05 / 252  # 5% annual
        
        # Vectorized Monte Carlo
        np.random.seed(42)
        returns = np.random.normal(drift, daily_vol, (num_sims, days))
        price_paths = current_option_price * np.exp(np.cumsum(returns, axis=1))
        
        hit_target = np.any(price_paths >= target_price, axis=1)
        probability = np.mean(hit_target)
        
        return round(min(probability, 0.95), 3)  # Cap at 95%
    except Exception:
        return 0.45  # Default 45%

def probability_hit_stop(current_option_price, stop_price, days, option_iv, num_sims=500):
    """
    Calculate probability of hitting stop loss using OPTION implied volatility.
    """
    try:
        # If stop is above current price, you're already below stop? No, that's inverted.
        # For a long call: stop should be BELOW current price
        # If stop is above current, you'd have already stopped out
        if stop_price >= current_option_price:
            return 0.85  # High probability of hitting stop (already near it)
        
        daily_vol = option_iv / np.sqrt(252)
        drift = -0.02 / 252  # Slight negative drift for stop probability
        
        np.random.seed(42)
        returns = np.random.normal(drift, daily_vol, (num_sims, days))
        price_paths = current_option_price * np.exp(np.cumsum(returns, axis=1))
        
        hit_stop = np.any(price_paths <= stop_price, axis=1)
        probability = np.mean(hit_stop)
        
        return round(probability, 3)
    except Exception:
        return 0.35  # Default 35%

def estimate_iv_percentile(current_iv, hv):
    """
    Estimate IV percentile using IV/HV spread as proxy.
    """
    try:
        if current_iv is None or hv is None or hv == 0:
            return 50
        
        current_iv_pct = current_iv * 100
        spread = current_iv_pct - hv
        
        # FIX: Normalize spread to percentile (assuming typical IV range 20-80%)
        # If IV is 50% and HV is 30%, spread = 20 → ~80th percentile
        # If IV is 30% and HV is 30%, spread = 0 → 50th percentile
        # If IV is 20% and HV is 40%, spread = -20 → ~20th percentile
        percentile = 50 + spread
        return max(5, min(95, percentile))  # Cap between 5-95%
    except Exception:
        return 50

# ========================
# MACRO & SECTOR CONTEXT FUNCTIONS
# ========================

def get_macro_data():
    """Fetch macro-level data for AI context including upcoming events"""
    macro_data = {}
    
    # VIX
    macro_data['vix'] = get_vix()
    
    # Market regime
    regime_text, regime_desc = get_market_regime(macro_data['vix'])
    macro_data['regime'] = regime_text
    macro_data['regime_description'] = regime_desc
    
    # SPY performance (market benchmark)
    try:
        spy = yf.Ticker("SPY")
        spy_hist = spy.history(period="5d")
        if not spy_hist.empty:
            spy_close = spy_hist['Close']
            macro_data['spy_change_5d'] = round(((spy_close.iloc[-1] / spy_close.iloc[0]) - 1) * 100, 1)
            macro_data['spy_price'] = round(spy_close.iloc[-1], 2)
    except:
        macro_data['spy_change_5d'] = 0
        macro_data['spy_price'] = 0
    
    # Sector ETFs
    sector_etfs = {
        'Semiconductors': 'SMH',
        'Technology': 'XLK',
        'Quantum/Computing': 'QTUM',
    }
    
    sector_data = {}
    for sector_name, etf_ticker in sector_etfs.items():
        try:
            etf = yf.Ticker(etf_ticker)
            etf_hist = etf.history(period="5d")
            if not etf_hist.empty:
                etf_close = etf_hist['Close']
                sector_data[sector_name] = {
                    'change_5d': round(((etf_close.iloc[-1] / etf_close.iloc[0]) - 1) * 100, 1),
                    'price': round(etf_close.iloc[-1], 2)
                }
        except:
            pass
    
    macro_data['sector_data'] = sector_data
    
    # ============================================================
    # NEW: Fetch upcoming economic events (next 10 days)
    # ============================================================
    macro_data['economic_events'] = get_economic_events(days_ahead=10)
    
    # ============================================================
    # NEW: Get VIX term structure (future VIX levels)
    # ============================================================
    try:
        vix_futures = yf.Ticker("VX")
        vix_futures_hist = vix_futures.history(period="5d")
        if not vix_futures_hist.empty:
            macro_data['vix_close'] = vix_futures_hist['Close'].iloc[-1]
    except:
        macro_data['vix_close'] = macro_data['vix']
    
    return macro_data

def get_sector_for_ticker(ticker):
    """Get sector and industry for a ticker"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return info.get('sector', 'Unknown'), info.get('industry', 'Unknown')
    except:
        return 'Unknown', 'Unknown'

def get_market_events_today():
    """Get major market events/news headlines"""
    try:
        api_key = st.secrets.get("FINNHUB_API_KEY")
        if not api_key:
            return []
        
        url = "https://finnhub.io/api/v1/news"
        params = {
            'category': 'general',
            'token': api_key
        }
        response = requests.get(url, params=params)
        if response.status_code == 200:
            articles = response.json()
            return articles[:3]  # Top 3 headlines
        return []
    except:
        return []

def get_economic_events(days_ahead=15):
    """
    Fetch upcoming economic events from Finnhub news headlines.
    (Economic calendar endpoint is not available on free tier)
    """
    try:
        api_key = st.secrets.get("FINNHUB_API_KEY")
        if not api_key:
            return []
        
        # Get general news
        url = "https://finnhub.io/api/v1/news"
        params = {
            'category': 'general',
            'token': api_key
        }
        response = requests.get(url, params=params)
        
        if response.status_code != 200:
            return []
        
        articles = response.json()
        if not articles:
            return []
        
        # Keywords that indicate economic events
        economic_keywords = [
            'Fed', 'FOMC', 'CPI', 'PPI', 'Nonfarm', 'Payrolls', 
            'Unemployment', 'GDP', 'Retail Sales', 'ISM', 'PMI',
            'Consumer Confidence', 'Inflation', 'Interest Rate',
            'Powell', 'Housing', 'Durable Goods', 'Trade',
            'Jobs', 'Claim', 'Manufacturing', 'Services', 'Consumer Price'
        ]
        
        # High impact keywords
        high_impact_keywords = [
            'FOMC', 'Fed', 'CPI', 'Nonfarm Payrolls', 'Interest Rate',
            'Powell', 'GDP', 'Inflation'
        ]
        
        events = []
        seen_events = set()
        
        for article in articles[:30]:
            headline = article.get('headline', '')
            summary = article.get('summary', '')
            text = (headline + ' ' + summary).lower()
            
            # Check if this is an economic event
            is_economic = False
            for keyword in economic_keywords:
                if keyword.lower() in text:
                    is_economic = True
                    break
            
            if not is_economic:
                continue
            
            # Parse date
            timestamp = article.get('datetime', 0)
            if timestamp == 0:
                continue
                
            event_date = datetime.fromtimestamp(timestamp).date()
            days_until = (event_date - datetime.now().date()).days
            
            # Only consider events in the future (0-10 days)
            if days_until < 0 or days_until > days_ahead:
                continue
            
            # Determine impact
            impact = "Medium"
            for hk in high_impact_keywords:
                if hk.lower() in text:
                    impact = "High"
                    break
            
            # Clean up headline
            clean_headline = headline[:80]
            if len(headline) > 80:
                clean_headline += "..."
            
            # Create unique key to avoid duplicates
            event_key = f"{clean_headline}_{event_date}"
            if event_key in seen_events:
                continue
            seen_events.add(event_key)
            
            events.append({
                'date': event_date,
                'days_until': days_until,
                'event': clean_headline,
                'impact': impact,
                'country': article.get('source', 'US'),
                'actual': '',
                'forecast': '',
                'previous': '',
                'unit': '',
                'source': article.get('source', 'Unknown'),
                'url': article.get('url', '#')
            })
        
        # Sort by date
        events.sort(key=lambda x: x['date'])
        
        return events[:10]
    
    except Exception as e:
        return []
        
def get_upcoming_earnings(ticker, days_ahead=10):
    try:
        earnings_date = get_earnings_date(ticker)
        if earnings_date is None:
            return None
        days_until = (earnings_date - datetime.now().date()).days
        if 0 <= days_until <= days_ahead:
            return {
                'date': earnings_date,
                'days_until': days_until,
                'event': 'Earnings Release',
                'impact': 'High',
                'ticker': ticker,
            }
        return None
    except Exception:
        return None

def get_stock_news(ticker, limit=5):
    """
    Get recent news for a specific stock using Finnhub
    
    Args:
        ticker: Stock ticker symbol
        limit: Number of news articles to return
    
    Returns:
        List of news articles with headlines and summaries
    """
    try:
        api_key = st.secrets.get("FINNHUB_API_KEY")
        if not api_key:
            return []
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        
        url = "https://finnhub.io/api/v1/company-news"
        params = {
            'symbol': ticker,
            'from': start_date.strftime('%Y-%m-%d'),
            'to': end_date.strftime('%Y-%m-%d'),
            'token': api_key
        }
        response = requests.get(url, params=params)
        
        if response.status_code != 200:
            return []
        
        articles = response.json()
        if not articles:
            return []
        
        # Format and return top articles
        formatted_news = []
        for item in articles[:limit]:
            formatted_news.append({
                'headline': item.get('headline', 'No title'),
                'summary': item.get('summary', '')[:200],
                'source': item.get('source', 'Unknown'),
                'datetime': datetime.fromtimestamp(item.get('datetime', 0)).strftime('%Y-%m-%d %H:%M'),
                'url': item.get('url', '#')
            })
        
        return formatted_news
    except Exception as e:
        return []

# ========================
# PUT/CALL RATIO & BETA ADJUSTMENT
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
            sentiment = "🔴 Bearish (High put volume)"
            interpretation = "Market participants are hedging or expecting downside"
        elif pc_ratio < 0.8:
            sentiment = "🟢 Bullish (High call volume)"
            interpretation = "Market participants are optimistic"
        else:
            sentiment = "⚪ Neutral"
            interpretation = "Balanced sentiment between puts and calls"
        
        return round(pc_ratio, 2), sentiment, interpretation, call_volume, put_volume
    except Exception as e:
        return None, None, None, None, None

def calculate_beta(ticker, market_ticker="SPY", period="1y"):
    try:
        stock = yf.Ticker(ticker)
        market = yf.Ticker(market_ticker)
        
        stock_hist = stock.history(period=period)
        market_hist = market.history(period=period)
        
        if stock_hist.empty or market_hist.empty:
            return 1.0, "Insufficient data"
        
        stock_returns = stock_hist['Close'].pct_change().dropna()
        market_returns = market_hist['Close'].pct_change().dropna()
        
        common_dates = stock_returns.index.intersection(market_returns.index)
        if len(common_dates) < 30:
            return 1.0, "Insufficient data"
        
        stock_returns_aligned = stock_returns[common_dates]
        market_returns_aligned = market_returns[common_dates]
        
        covariance = np.cov(stock_returns_aligned, market_returns_aligned)[0][1]
        variance = np.var(market_returns_aligned)
        
        if variance == 0:
            return 1.0, "Calculation error"
        
        beta = covariance / variance
        
        if beta > 1.5:
            interpretation = "🔴 HIGH BETA - Significantly more volatile than market"
        elif beta > 1.2:
            interpretation = "🟡 ELEVATED BETA - More volatile than market"
        elif beta > 0.8:
            interpretation = "🟢 MARKET BETA - Similar volatility to market"
        elif beta > 0.5:
            interpretation = "🟡 LOW BETA - Less volatile than market"
        else:
            interpretation = "🔵 VERY LOW BETA - Defensive stock"
        
        return round(beta, 2), interpretation
    except Exception as e:
        return 1.0, f"Error: {str(e)[:50]}"

def calculate_beta_adjusted_risk(base_risk_score, beta):
    adjustment_factor = 0.7 + (beta * 0.3)
    adjustment_factor = max(0.5, min(1.5, adjustment_factor))
    
    adjusted_risk = base_risk_score * adjustment_factor
    adjusted_risk = max(0, min(100, adjusted_risk))
    
    return round(adjusted_risk, 1), adjustment_factor

def calculate_iv_hv_spread(current_iv, hv):
    if current_iv is None or hv == 0:
        return 0, "N/A"
    spread = (current_iv * 100) - hv
    if spread > 10:
        status = "🔴 Expensive (IV > HV)"
    elif spread < -10:
        status = "🟢 Cheap (IV < HV)"
    else:
        status = "🟡 Fair (IV ≈ HV)"
    return round(spread, 1), status

def calculate_skew(calls_df, puts_df, current_price, at_the_money_strike=None):
    try:
        if at_the_money_strike is None:
            atm_strike = current_price
        else:
            atm_strike = at_the_money_strike
        
        call_atm = calls_df.iloc[(calls_df['strike'] - atm_strike).abs().argsort()[:1]]
        put_atm = puts_df.iloc[(puts_df['strike'] - atm_strike).abs().argsort()[:1]]
        
        call_iv = call_atm['impliedVolatility'].iloc[0] if not call_atm.empty else 0
        put_iv = put_atm['impliedVolatility'].iloc[0] if not put_atm.empty else 0
        
        skew = put_iv - call_iv if put_iv and call_iv else 0
        
        if skew > 0.05:
            status = "⚠️ Negative Skew (Puts expensive - Bearish bias)"
        elif skew < -0.05:
            status = "✅ Positive Skew (Calls expensive - Bullish bias)"
        else:
            status = "⚪ Neutral Skew"
        
        return round(skew * 100, 1), status
    except Exception:
        return 0, "N/A"

def calculate_term_structure(ticker, expiries):
    term_data = []
    for exp in expiries[:5]:
        try:
            calls, puts = get_cached_option_chain(ticker, exp)
            if calls is not None and not calls.empty:
                atm_idx = (calls['strike'] - st.session_state.price).abs().argsort()[:3]
                avg_iv = calls.iloc[atm_idx]['impliedVolatility'].mean()
                days = (pd.to_datetime(exp).date() - datetime.now().date()).days
                term_data.append({'expiry': exp, 'days': days, 'iv': avg_iv})
        except:
            continue
    
    if len(term_data) >= 2:
        if term_data[0]['iv'] < term_data[-1]['iv']:
            structure = "🟢 Contango (Upward sloping - Normal)"
        else:
            structure = "🔴 Backwardation (Downward sloping - Stress)"
        return term_data, structure
    return term_data, "Insufficient data"

def calculate_max_pain(calls_df, puts_df, strikes):
    try:
        spot = st.session_state.get('price')
        if spot is None or spot <= 0:
            return None
        if calls_df is None or calls_df.empty or puts_df is None or puts_df.empty:
            return None

        low_band = spot * 0.5
        high_band = spot * 1.5
        valid_strikes = [
            s for s in strikes
            if s is not None and pd.notna(s) and float(s) > 0 and low_band <= float(s) <= high_band
        ]
        if not valid_strikes:
            return None

        calls_valid = calls_df[calls_df['strike'].between(low_band, high_band)]
        puts_valid = puts_df[puts_df['strike'].between(low_band, high_band)]
        if calls_valid.empty and puts_valid.empty:
            return None

        max_pain = None
        min_pain_value = float('inf')

        for strike in valid_strikes:
            call_pain = 0.0
            put_pain = 0.0

            call_matches = calls_valid[calls_valid['strike'] == strike]
            if not call_matches.empty and 'openInterest' in call_matches.columns:
                call_oi = float(call_matches['openInterest'].fillna(0).iloc[0])
                if call_oi > 0:
                    call_pain = call_oi * max(0.0, spot - float(strike)) / 100.0

            put_matches = puts_valid[puts_valid['strike'] == strike]
            if not put_matches.empty and 'openInterest' in put_matches.columns:
                put_oi = float(put_matches['openInterest'].fillna(0).iloc[0])
                if put_oi > 0:
                    put_pain = put_oi * max(0.0, float(strike) - spot) / 100.0

            total_pain = call_pain + put_pain
            if total_pain < min_pain_value:
                min_pain_value = total_pain
                max_pain = float(strike)

        return max_pain
    except Exception:
        return None

def get_vix():
    try:
        vix = yf.Ticker("^VIX")
        hist = vix.history(period="1d")
        if not hist.empty:
            return round(hist['Close'].iloc[-1], 1)
        return 15.0
    except:
        return 15.0

def get_market_regime(vix):
    if vix < 12:
        return "🟢 LOW VOL", "Options cheap, low probability of large moves"
    elif vix < 20:
        return "🟢 OPTIMAL", "Normal volatility regime. 60 DTE calls favorable."
    elif vix < 25:
        return "🟡 ELEVATED", "Elevated volatility. Options expensive but higher gamma potential"
    else:
        return "🔴 HIGH VOL", "High volatility. Options overpriced. Caution with long calls"

def get_earnings_date(ticker):
    try:
        stock = yf.Ticker(ticker)
        cal = stock.calendar
        raw_dates = None

        if isinstance(cal, dict):
            raw_dates = cal.get("Earnings Date")
        elif cal is not None and not getattr(cal, "empty", True):
            if "Earnings Date" in cal.index:
                raw_dates = cal.loc["Earnings Date"]

        candidates = []
        if raw_dates is not None:
            if isinstance(raw_dates, (list, tuple, pd.Series, np.ndarray, pd.Index)):
                candidates.extend(list(raw_dates))
            else:
                candidates.append(raw_dates)

        # Fallback to earnings_dates table if calendar is empty/missing
        if not candidates:
            ed = stock.get_earnings_dates(limit=8)
            if ed is not None and not ed.empty:
                today = datetime.now().date()
                future_dates = [idx.date() for idx in ed.index if idx.date() >= today]
                if future_dates:
                    return min(future_dates)
                return ed.index[0].date()

        today = datetime.now().date()
        parsed = []
        for item in candidates:
            if item is None or (isinstance(item, float) and np.isnan(item)):
                continue
            dt = pd.to_datetime(item, errors="coerce")
            if pd.notna(dt):
                parsed.append(dt.date())

        if not parsed:
            return None
        future = [d for d in parsed if d >= today]
        return min(future) if future else max(parsed)
    except Exception:
        return None

# ========================
# PHASE 5: HELPER FUNCTIONS
# ========================

def calculate_gamma_theta_ratio(gamma, theta):
    """Calculate Gamma/Theta ratio for acceleration potential."""
    if gamma is None or theta is None:
        return 0.0
    if theta == 0:
        return 0.0
    try:
        gamma = float(gamma)
        theta = float(theta)
        ratio = abs(gamma / theta) if theta != 0 else 0.0
        return min(ratio, 3.0)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0
        
def apply_skew_penalty(ev, skew):
    """Apply penalty to EV based on put/call skew."""
    if skew < -0.05:
        return ev * 0.85
    elif skew > 0.05:
        return ev * 1.05
    return ev

def calculate_enhanced_cts(delta, p_touch, gamma_theta_ratio, tech_score):
    """
    Enhanced Composite Score with Gamma/Theta ratio.
    Weights: Delta 30%, Touch Prob 30%, Gamma/Theta 20%, Technical 20%
    """
    delta = float(delta) if delta is not None else 0.0
    p_touch = float(p_touch) if p_touch is not None else 0.0
    gamma_theta_ratio = float(gamma_theta_ratio) if gamma_theta_ratio is not None else 0.0
    tech_score = float(tech_score) if tech_score is not None else 0.0
    
    delta = max(0.0, min(1.0, delta))
    p_touch = max(0.0, min(1.0, p_touch))
    gamma_theta_ratio = max(0.0, gamma_theta_ratio)
    tech_score = max(0.0, min(3.0, tech_score))
    
    normalized_gt = min(gamma_theta_ratio / 2.0, 1.0)
    
    cts = (delta * 0.30 + 
           p_touch * 0.30 + 
           normalized_gt * 0.20 + 
           (tech_score / 3.0) * 0.20)
    
    return int(cts * 100)

def get_best_contract_for_strategy(ticker, profit_target_pct, stop_loss_pct, current_price, min_dte, max_dte, delta_min, delta_max):
    """Get the best contract for a strategy within a DTE range."""
    try:
        stock_obj = yf.Ticker(ticker)
        all_expiries = list(stock_obj.options)
        
        if not all_expiries:
            return None
        
        today = datetime.now().date()
        
        valid_expiries = []
        for exp in all_expiries:
            days = (pd.to_datetime(exp).date() - today).days
            if min_dte <= days <= max_dte:
                valid_expiries.append((exp, days))
        
        if not valid_expiries:
            return None
        
        best_contract = None
        best_ev = -float('inf')
        
        for exp_date, days_exp in valid_expiries:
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
                    except:
                        pass
                    
                    gt_ratio = calculate_gamma_theta_ratio(g, t)
                    cts = calculate_enhanced_cts(d, p_touch, gt_ratio, 2)
                    
                    if ev_val > best_ev:
                        best_ev = ev_val
                        best_contract = {
                            'strike': row['strike'],
                            'mid': mid_p,
                            'expiry': exp_date,
                            'days': days_exp,
                            'delta': d,
                            'ev': ev_val,
                            'cts': cts,
                            'iv': row['impliedVolatility'],
                            'gamma': g,
                            'theta': t,
                            'gamma_theta_ratio': gt_ratio
                        }
        
        return best_contract
    except Exception as e:
        return None

# --- DASHBOARD HELPER FUNCTIONS ---
def calculate_strict_verdict(vix, rsi, iv_hv_spread, earnings_days, sentiment_score):
    conditions_passed = 0
    
    if 12 <= vix <= 25:
        conditions_passed += 1
    
    if 30 <= rsi <= 70:
        conditions_passed += 1
    
    if -10 <= iv_hv_spread <= 10:
        conditions_passed += 1
    
    if earnings_days is None or earnings_days > 7:
        conditions_passed += 1
    
    if sentiment_score > -0.3:
        conditions_passed += 1
    
    if conditions_passed >= 4:
        return "✅ BUY", conditions_passed, 72 + (conditions_passed * 5)
    elif conditions_passed >= 2:
        return "⏳ WAIT", conditions_passed, 40 + (conditions_passed * 10)
    else:
        return "❌ DROP", conditions_passed, 20 + (conditions_passed * 5)

def calculate_weighted_verdict(vix, rsi, iv_hv_spread, sentiment_score, skew, beta):
    if 12 <= vix <= 25:
        vix_score = 100
    elif vix < 12:
        vix_score = 50
    else:
        vix_score = max(0, 100 - (vix - 25) * 4)
    
    if 30 <= rsi <= 70:
        rsi_score = 100
    elif rsi > 70:
        rsi_score = max(0, 100 - (rsi - 70) * 3)
    else:
        rsi_score = max(0, 100 - (30 - rsi) * 3)
    
    if -10 <= iv_hv_spread <= 10:
        spread_score = 100
    elif iv_hv_spread > 20:
        spread_score = 0
    elif iv_hv_spread < -20:
        spread_score = 50
    else:
        spread_score = 100 - abs(iv_hv_spread) * 2
    
    sentiment_score_normalized = max(0, min(100, (sentiment_score + 1) * 50))
    
    if skew > 0:
        skew_score = 100
    elif skew == 0:
        skew_score = 60
    else:
        skew_score = 20
    
    if 0.8 <= beta <= 1.2:
        beta_score = 100
    elif 1.2 < beta <= 1.5:
        beta_score = 70
    elif beta < 0.8:
        beta_score = 80
    else:
        beta_score = 40
    
    total_weighted = (vix_score * 0.20 + rsi_score * 0.15 + spread_score * 0.20 + 
                      sentiment_score_normalized * 0.20 + skew_score * 0.15 + beta_score * 0.10)
    
    confidence = round(total_weighted, 1)
    
    if confidence >= 65:
        return "✅ BUY", confidence
    elif confidence >= 40:
        return "⏳ WAIT", confidence
    else:
        return "❌ DROP", confidence

def calculate_path_expectation(rsi, sentiment_score, atr_trend, vix_trend):
    if rsi > 55 and sentiment_score > 0.3:
        return "🚀 Straight up", "Strong momentum + bullish sentiment"
    elif 40 <= rsi <= 55 and sentiment_score > 0:
        return "📉📈 Pullback then rise", "Neutral RSI with positive sentiment - expect dip before breakout"
    elif rsi < 40 and sentiment_score < 0:
        return "📉 More downside first", "Weak RSI + bearish sentiment"
    else:
        return "📈 Gradual rise", "Mixed signals - expect slower appreciation"

def get_strategy_for_expiry(ticker, expiry, delta_min, delta_max, profit_target_pct, stop_loss_pct, current_price):
    """Get the best strategy contract for a given expiry and delta range."""
    try:
        calls_df, _ = get_cached_option_chain(ticker, expiry)
        if calls_df is None or calls_df.empty:
            return None
        
        days_to_expiry = (pd.to_datetime(expiry).date() - datetime.now().date()).days
        t_yrs = max(days_to_expiry, 1) / 365
        
        best_contract = None
        best_ev = -float('inf')
        
        for _, row in calls_df.iterrows():
            mid_p = (row['bid'] + row['ask']) / 2 if row['bid'] > 0 else row['lastPrice']
            if mid_p <= 0 or row['impliedVolatility'] <= 0:
                continue
            
            d, g, t, v = calculate_greeks(current_price, row['strike'], t_yrs, 0.05, row['impliedVolatility'])
            
            if delta_min <= d <= delta_max:
                p_touch = calculate_p_touch(current_price, row['strike'], t_yrs, row['impliedVolatility'])
                ev_val = (p_touch * (mid_p * (1 + profit_target_pct / 100))) - ((1 - p_touch) * (mid_p * (stop_loss_pct / 100)))
                cts = int(((d * 0.4) + (p_touch * 0.4) + (0.5 * 0.2)) * 100)
                
                if ev_val > best_ev:
                    best_ev = ev_val
                    best_contract = {
                        'strike': row['strike'],
                        'mid': mid_p,
                        'delta': d,
                        'ev': ev_val,
                        'cts': cts,
                        'days': days_to_expiry,
                        'iv': row['impliedVolatility'],
                        'gamma': g,
                        'theta': t,
                        'gamma_theta_ratio': calculate_gamma_theta_ratio(g, t)
                    }
        
        return best_contract
    except Exception:
        return None

def estimate_pullback_entry(current_price, atr_pct, rsi, sentiment_score, curr_indicators, max_pain=None):
    """
    Estimate optimal entry price during pullback based on multiple technical factors
    """
    if 40 <= rsi <= 45:
        pullback_pct = atr_pct * 1.5
        confidence = "Medium-High"
    elif 45 < rsi <= 50:
        pullback_pct = atr_pct * 1.0
        confidence = "High"
    else:
        pullback_pct = atr_pct * 0.7
        confidence = "Medium"
    
    if sentiment_score > 0.5:
        pullback_pct = pullback_pct * 0.7
        sentiment_effect = "Strong bullish sentiment limiting downside"
    elif sentiment_score > 0.2:
        pullback_pct = pullback_pct * 0.85
        sentiment_effect = "Positive sentiment providing support"
    else:
        sentiment_effect = "Neutral sentiment - technical pullback expected"
    
    estimated_entry = current_price * (1 - pullback_pct / 100)
    
    lower_band = curr_indicators['lower']
    middle_band = curr_indicators['sma20']
    
    return {
        'estimated_entry': round(estimated_entry, 2),
        'pullback_percent': round(pullback_pct, 1),
        'confidence': confidence,
        'sentiment_effect': sentiment_effect,
        'technical_levels': {
            'sma20_support': round(middle_band, 2),
            'lower_bb_support': round(lower_band, 2),
            'max_pain_support': round(max_pain, 2) if max_pain and max_pain < current_price else None
        }
    }

def get_pullback_entry_recommendation(current_price, hist_data, max_pain, rsi, sentiment_score, atr_pct):
    """
    Generate complete pullback entry recommendation with trend awareness
    """
    curr_indicators, _ = get_technicals(hist_data)
    price_vs_sma20 = ((current_price / curr_indicators['sma20']) - 1) * 100
    
    if price_vs_sma20 > 15:
        trend_factor = 0.4
        max_allowed_pullback = 5
        trend_note = "Strong uptrend - limited pullback expected (4-5%)"
    elif price_vs_sma20 > 10:
        trend_factor = 0.55
        max_allowed_pullback = 7
        trend_note = "Moderate uptrend - shallow pullback expected (5-7%)"
    elif price_vs_sma20 > 5:
        trend_factor = 0.7
        max_allowed_pullback = 9
        trend_note = "Mild uptrend - moderate pullback possible (7-9%)"
    elif price_vs_sma20 < -8:
        trend_factor = 1.3
        max_allowed_pullback = 15
        trend_note = "Downtrend - deeper pullback possible"
    else:
        trend_factor = 1.0
        max_allowed_pullback = 10
        trend_note = "Normal range"
    
    if price_vs_sma20 > 10:
        bollinger_entry = curr_indicators['sma20']
    else:
        bollinger_entry = curr_indicators['lower']
    
    sma_entry = curr_indicators['sma20']
    max_pain_entry = max_pain if max_pain and max_pain < current_price else None
    atr_entry = current_price * (1 - (atr_pct * trend_factor) / 100)
    
    entries = []
    weights = []
    
    atr_weight = 0.35 if rsi < 45 else 0.25
    entries.append(atr_entry)
    weights.append(atr_weight)
    
    entries.append(bollinger_entry)
    weights.append(0.35)
    
    sma_weight = 0.3 if price_vs_sma20 > 10 else 0.2
    entries.append(sma_entry)
    weights.append(sma_weight)
    
    if max_pain_entry:
        entries.append(max_pain_entry)
        weights.append(0.2)
    else:
        weights = [w/sum(weights) for w in weights]
    
    weighted_entry = sum(e * w for e, w in zip(entries, weights))
    
    if sentiment_score > 0.5:
        entry_adjustment = 0.98
        sentiment_text = "Strongly Bullish - Limited downside expected"
    elif sentiment_score > 0.2:
        entry_adjustment = 0.96
        sentiment_text = "Bullish - Moderate pullback possible"
    elif sentiment_score > 0:
        entry_adjustment = 0.94
        sentiment_text = "Leaning Bullish - Moderate pullback possible"
    else:
        entry_adjustment = 0.91
        sentiment_text = "Neutral - Technical pullback expected"
    
    final_entry = weighted_entry * entry_adjustment
    actual_pullback_pct = ((current_price - final_entry) / current_price) * 100
    
    if actual_pullback_pct > max_allowed_pullback:
        final_entry = current_price * (1 - max_allowed_pullback / 100)
        actual_pullback_pct = max_allowed_pullback
    
    min_reasonable_entry = curr_indicators['sma20'] * 0.92
    if final_entry < min_reasonable_entry:
        final_entry = min_reasonable_entry
        actual_pullback_pct = ((current_price - final_entry) / current_price) * 100
    
    if rsi > 65:
        estimated_days = 1
    elif rsi > 55:
        estimated_days = 2
    elif rsi > 45:
        estimated_days = 3
    elif rsi > 35:
        estimated_days = 4
    else:
        estimated_days = 5
    
    conservative_entry = final_entry * 1.02
    aggressive_entry = final_entry * 0.98
    
    return {
        'estimated_entry': round(final_entry, 2),
        'entry_range': {
            'aggressive': round(aggressive_entry, 2),
            'conservative': round(conservative_entry, 2),
            'optimal': round(final_entry, 2)
        },
        'support_levels': {
            'first_support': round(sma_entry, 2),
            'second_support': round(curr_indicators['lower'], 2),
            'deep_support': round(max_pain_entry, 2) if max_pain_entry else round(curr_indicators['lower'] * 0.97, 2)
        },
        'estimated_pullback_pct': round(actual_pullback_pct, 1),
        'estimated_days_to_pullback': estimated_days,
        'sentiment_text': sentiment_text,
        'trend_note': trend_note,
        'current_price': current_price,
        'atr_pct': round(atr_pct, 1),
        'price_vs_sma20': round(price_vs_sma20, 1)
    }

# ========================
# GROQ RETRY LOGIC
# ========================
def call_groq_with_retry(client, prompt, max_retries=2, base_delay=2):
    models_to_try = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.6-27b",
        "groq/compound",
        "openai/gpt-oss-20b",
    ]
    
    for model in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are a financial analyst specializing in stock market news summarization."},
                        {"role": "user", "content": prompt}
                    ],
                    model=model,
                    max_tokens=600,
                    temperature=0.3,
                )
                return response.choices[0].message.content
            except Exception as e:
                error_str = str(e)
                if "404" in error_str or "model" in error_str.lower():
                    st.warning(f"⚠️ Model {model} not available, trying next...")
                    break
                elif "429" in error_str or "rate limit" in error_str.lower():
                    if attempt < max_retries - 1:
                        wait_time = base_delay * (2 ** attempt)
                        st.warning(f"⏳ Rate limit on {model}. Waiting {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                    else:
                        break
                else:
                    st.warning(f"⚠️ Error with {model}: {error_str[:100]}")
                    break
    
    st.error("❌ All models failed. Please check your Groq API configuration.")
    return None
    
# --- AI RESEARCH WITH SENTIMENT ---
def fetch_news_finnhub(ticker):
    api_key = st.secrets.get("FINNHUB_API_KEY")
    if not api_key:
        return None
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        url = "https://finnhub.io/api/v1/company-news"
        params = {
            'symbol': ticker,
            'from': start_date.strftime('%Y-%m-%d'),
            'to': end_date.strftime('%Y-%m-%d'),
            'token': api_key
        }
        response = requests.get(url, params=params)
        if response.status_code != 200:
            return None
        articles = response.json()
        if not articles:
            return None
        formatted_news = []
        for item in articles[:8]:
            formatted_news.append({
                'title': item.get('headline', 'No title'),
                'link': item.get('url', '#'),
                'publisher': item.get('source', 'Unknown'),
                'datetime': datetime.fromtimestamp(item.get('datetime', 0)).strftime('%Y-%m-%d %H:%M'),
                'summary': item.get('summary', '')[:200]
            })
        return formatted_news
    except Exception as e:
        return None

def get_ai_research(ticker):
    groq_api_key = st.secrets.get("GROQ_API_KEY")
    cache_key = f"news_sentiment_{ticker}"
    cached_response = st.session_state.ai_cache.get(cache_key)
    if cached_response:
        return cached_response
    
    news_articles = fetch_news_finnhub(ticker)
    if not news_articles:
        return f"ℹ️ No recent news found for {ticker}"
    
    current_price = get_cached_current_price(ticker)
    price_context = f" at ${current_price:.2f}" if current_price else ""
    
    news_text = "\n\n".join([
        f"**News {i+1}** (Source: {item['publisher']}, Time: {item['datetime']})\n"
        f"Title: {item['title']}\n"
        f"Summary: {item['summary']}"
        for i, item in enumerate(news_articles)
    ])
    
    prompt = f"""
    You are a quantitative financial analyst. Analyze the following news articles for stock {ticker}{price_context}.
    
    NEWS ARTICLES:
    {news_text}
    
    Return ONLY valid JSON. Do not include any other text. Use this exact structure:
    {{
        "sentiment_score": float between -1.0 and 1.0,
        "sentiment_label": "Bullish" or "Neutral" or "Bearish",
        "catalyst": "description of upcoming event or null",
        "catalyst_date": "YYYY-MM-DD or null",
        "catalyst_impact": "High/Medium/Low or null",
        "key_themes": ["theme1", "theme2", "theme3"],
        "summary": "brief 1-sentence summary",
        "risk_adjustment": integer between -20 and 20
    }}
    """
    
    try:
        client = Groq(api_key=groq_api_key)
        response_text = call_groq_with_retry(client, prompt)
        
        if response_text is None:
            result = f"### 📰 Recent News for {ticker}\n\n"
            for i, item in enumerate(news_articles[:5]):
                result += f"**{i+1}. {item['title']}**  \n📌 {item['publisher']}\n\n"
            sentiment_data = {"sentiment_score": 0.0, "sentiment_label": "Neutral", "risk_adjustment": 0}
        else:
            import json as json_lib
            try:
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    json_str = response_text[json_start:json_end]
                    sentiment_data = json_lib.loads(json_str)
                else:
                    raise ValueError("No JSON found")
            except:
                sentiment_data = {"sentiment_score": 0.0, "sentiment_label": "Neutral", "risk_adjustment": 0}
            
            sentiment_color = "🟢" if sentiment_data.get('sentiment_score', 0) > 0.3 else ("🔴" if sentiment_data.get('sentiment_score', 0) < -0.3 else "⚪")
            result = f"""
### 🤖 AI Sentiment Analysis for {ticker}

{sentiment_color} **Sentiment Score:** {sentiment_data.get('sentiment_score', 0):.2f} ({sentiment_data.get('sentiment_label', 'Neutral')})

**Key Themes:**
"""
            for theme in sentiment_data.get('key_themes', [])[:3]:
                result += f"- {theme}\n"
            
            if sentiment_data.get('catalyst'):
                result += f"""
**📅 Catalyst Detected:** {sentiment_data['catalyst']}
   - Impact: {sentiment_data.get('catalyst_impact', 'Medium')}
"""
            
            result += f"""
**📝 Summary:** {sentiment_data.get('summary', 'No summary available')}

---
### 📰 News Headlines
"""
            for i, item in enumerate(news_articles[:5]):
                result += f"**{i+1}. {item['title']}**  \n📌 {item['publisher']} | 🕐 {item['datetime']}\n\n"
        
        st.session_state.ai_cache.set(cache_key, result)
        st.session_state.current_sentiment = sentiment_data
        
        return result
    except Exception as e:
        fallback = f"### 📰 Recent News for {ticker}\n\n"
        for i, item in enumerate(news_articles[:5]):
            fallback += f"**{i+1}. {item['title']}**  \n📌 {item['publisher']} | 🕐 {item['datetime']}\n\n"
        return fallback

# ========================
# AI CHAT FUNCTIONS
# ========================
def get_ai_chat_response(ticker, user_question, chat_history, stock_metrics):
    context_str = ""
    for key, value in stock_metrics.items():
        if value is not None:
            context_str += f"- {key}: {value}\n"
    
    history_str = ""
    for msg in chat_history[-5:]:
        if msg['role'] == 'user':
            history_str += f"User: {msg['content']}\n"
        else:
            history_str += f"AI: {msg['content']}\n"
    
    prompt = f"""
You are a professional options trader and quantitative analyst. You have access to the following data for {ticker}:

STOCK METRICS:
{context_str}

CONVERSATION HISTORY:
{history_str}

USER QUESTION: {user_question}

Provide a professional, concise, and actionable response. Focus on options trading implications. 
If the user asks about anything not related to stocks, options, or trading, politely redirect them to trading-related topics.
Keep your response to 2-4 paragraphs maximum.
"""
    
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY")
        if not groq_api_key:
            return "⚠️ Groq API key not configured. Please add it to your secrets."
        
        client = Groq(api_key=groq_api_key)
        response = call_groq_with_retry(client, prompt)
        
        if response:
            return response
        else:
            return "⚠️ AI response temporarily unavailable. Please try again later."
    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# --- CORE MATH & OPTIONS QUANT ENGINES ---
def calculate_greeks(S, K, T, r, sigma, type="call"):
    if T <= 0 or sigma <= 0 or S <= 0: return 0.0, 0.0, 0.0, 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    delta = norm.cdf(d1) if type == "call" else norm.cdf(d1) - 1
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    
    if type == "call":
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    
    vega = (S * norm.pdf(d1) * np.sqrt(T)) / 100
    
    return round(delta, 3), round(gamma, 4), round(theta, 3), round(vega, 3)

def calculate_p_touch(S, K, T, sigma):
    if T <= 0 or sigma <= 0 or S <= 0: return 0.0
    d1 = (np.log(S / K) + (0.05 + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    p_itm = norm.cdf(d1) if S < K else 1.0 - norm.cdf(d1)
    p_touch = min(p_itm * 2.0, 0.99)
    return round(p_touch, 3)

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

def get_hybrid_recommendation(option_price, entry_price, target, stop_loss, 
                               days_left, current_delta, current_theta, current_iv,
                               cts, ev, tech_score, ema_status, macd_trend, macd_days,
                               touch_prob, iv_percentile=None):
    pnl_pct = ((option_price - entry_price) / entry_price) * 100 if entry_price > 0 else 0
    
    if option_price <= stop_loss:
        return "🔴 EXIT - STOP LOSS", f"Stop loss hit at ${stop_loss:.2f}"
    if ev is not None and ev < 0:
        return "🔴 EXIT - NO EDGE", f"Expected Value negative: ${ev:.2f}"
    if option_price >= target:
        return "🟢 TAKE PROFITS", f"Target ${target:.2f} reached"
    if option_price >= target * 0.8:
        return "🟡 PARTIAL EXIT", f"80% to target"
    if days_left < 7:
        return "🟠 TIME DECAY", f"{days_left} days left"
    if current_delta < 0.25:
        return "🟠 PROBABILITY DECAY", f"Delta fell to {current_delta:.2f}"
    if ema_status == "bearish_cross":
        return "🟠 TECHNICAL EXIT", "8 EMA crossed below 20 EMA"
    if macd_trend == "falling" and macd_days >= 3:
        return "🟠 TECHNICAL EXIT", f"MACD falling for {macd_days} days"
    if (pnl_pct > 0 and pnl_pct < 25 and current_delta > 0.45 and 
        cts is not None and cts > 65 and ema_status in ["bullish", "bullish_cross"]):
        return "🟢 ADD MORE", f"High conviction | CTS: {cts}"
    if (cts is not None and cts > 55 and ema_status in ["bullish", "bullish_cross"] and 
        macd_trend == "rising" and ev is not None and ev > 0.25):
        return "🔵 STRONG HOLD", f"All metrics aligned"
    return "🔵 HOLD", f"Normal monitoring"

# --- PAGE CONFIG & SESSION STATE ---
state_keys = {
    'price': None, 'trend': None, 'sma20': 0, 'pct_change': 0, 
    'stock_name': None, 'expiries': [], 'current_ticker': "", 
    'credits_used': 0, 'ai_brief': "", 'last_refresh': "Never", 'hist_data': pd.DataFrame(),
    'global_conservative': None, 'global_aggressive': None, 'global_speculative': None,
    'ai_cache': None, 'profit_target_pct': 100, 'stop_loss_pct': 30,
    'current_sentiment': None, 'active_tab': 0, 'last_ai_refresh': None,
    'chat_history': [], 'initial_ai_message_sent': False,
    'last_selected_expiry': None
}
for key, default in state_keys.items():
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state.ai_cache is None:
    st.session_state.ai_cache = SimpleCache()

# --- SIDEBAR (SIMPLIFIED) ---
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

    has_live_sentiment = st.session_state.current_sentiment is not None
    proxy_mode_val, _ = resolve_run_mode(
        sentiment_data=st.session_state.current_sentiment,
        has_live_feeds=has_live_sentiment,
    )
    cfg = AnalyzerConfig(
        enable_bounce_buy=enable_bounce_buy,
        bounce_target_mult=bounce_target_mult,
        bounce_size_mult=bounce_size_mult,
        weekly_budget=weekly_budget,
        max_positions_per_week=max_positions_per_week,
        proxy_mode=proxy_mode_val,
    )
   
    st.divider()
    
    if st.session_state.expiries and len(st.session_state.expiries) > 0:
        st.subheader("🔍 Workspace Adjuster")
        current_index = 0
        if st.session_state.last_selected_expiry and st.session_state.last_selected_expiry in st.session_state.expiries:
            current_index = st.session_state.expiries.index(st.session_state.last_selected_expiry)
        
        expiry = st.selectbox(
            "Select Expiry for Analysis Tabs:", 
            st.session_state.expiries,
            index=current_index,
            help="Select any expiry to update the Conservative, Aggressive, and Speculative tabs below"
        )
        
        if expiry != st.session_state.get('last_selected_expiry'):
            st.session_state.last_selected_expiry = expiry
            st.rerun()
    else:
        if fetch_btn:
            st.info("⏳ Loading expiries... Please wait a moment.")
        else:
            st.info("👈 Enter a ticker and click 'Analyze' to see option chains")
    
    st.divider()
    
    if st.button("🗑️ Clear Cache", help="Clear cached data if you're seeing stale information", use_container_width=True):
        st.cache_data.clear()
        for key in ['expiries', 'last_selected_expiry', 'price', 'hist_data', 'stock_name', 'trend', 'pct_change', 'tech_score', 'verdict_reasons', 'global_conservative', 'global_aggressive', 'global_speculative', 'data_fetched']:
            if key in st.session_state:
                del st.session_state[key]
        st.success("Cache cleared! Refresh the page to reload data.")
        st.rerun()

# --- DATA FETCHING & GLOBAL SCANS (Analysis Tab) ---
if fetch_btn:
    st.session_state.current_ticker = ticker_input
    st.session_state.ai_brief = "" 
    st.session_state.global_conservative = None
    st.session_state.global_aggressive = None
    st.session_state.global_speculative = None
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
            current_price = get_cached_current_price(ticker_input)
            
            if current_price is None or pd.isna(current_price):
                if not hist['Close'].isna().all():
                    current_price = float(hist['Close'].iloc[-1])
                    st.caption("⚠️ Using last closing price (market may be closed)")
                else:
                    st.error(f"❌ Could not determine current price for {ticker_input}")
                    st.session_state.price = None
            
            if current_price is not None and not pd.isna(current_price):
                st.session_state.price = float(current_price)
            else:
                st.session_state.price = None
                st.error(f"❌ No valid price found for {ticker_input}")
            
            stock_info = get_cached_stock_info(ticker_input)
            st.session_name = stock_info.get('longName', ticker_input) if stock_info else ticker_input
            st.session_state.stock_name = st.session_name
            
            stock_obj = yf.Ticker(ticker_input)
            all_expiries = list(stock_obj.options)
            st.session_state.expiries = all_expiries
            
            today = datetime.now().date()
            closest_to_90 = None
            closest_diff_90 = float('inf')
            for exp in all_expiries:
                days = (pd.to_datetime(exp).date() - today).days
                diff = abs(days - 90)
                if diff < closest_diff_90:
                    closest_diff_90 = diff
                    closest_to_90 = exp
            
            if closest_to_90:
                st.session_state.last_selected_expiry = closest_to_90
            
            sma20_val = hist['Close'].rolling(window=20).mean().iloc[-1]
            st.session_state.trend = "Bullish" if st.session_state.price > sma20_val else "Bearish"
            st.session_state.pct_change = ((st.session_state.price / hist['Close'].iloc[-20]) - 1) * 100
            
            df_tech_init = hist.copy()
            curr_init, prev_init = get_technicals(df_tech_init)
            
            st.session_state.tech_score = 0
            st.session_state.verdict_reasons = []
            if curr_init['ema8'] > curr_init['ema20']:
                st.session_state.tech_score += 1
                st.session_state.verdict_reasons.append("Short-term momentum (8 EMA) is leading.")
            if curr_init['hist'] > prev_init['hist']:
                st.session_state.tech_score += 1
                st.session_state.verdict_reasons.append("MACD histogram is rising.")
            if st.session_state.price > sma20_val:
                st.session_state.tech_score += 1
                st.session_state.verdict_reasons.append("Price is above 20-day baseline.")

            cons_contract = get_best_contract_for_strategy(
                ticker_input, profit_target_pct, stop_loss_pct, st.session_state.price,
                min_dte=60, max_dte=365, delta_min=0.50, delta_max=0.60
            )
            aggr_contract = get_best_contract_for_strategy(
                ticker_input, profit_target_pct, stop_loss_pct, st.session_state.price,
                min_dte=30, max_dte=45, delta_min=0.40, delta_max=0.49
            )
            spec_contract = get_best_contract_for_strategy(
                ticker_input, profit_target_pct, stop_loss_pct, st.session_state.price,
                min_dte=15, max_dte=30, delta_min=0.30, delta_max=0.39
            )
            
            if cons_contract:
                st.session_state.global_conservative = cons_contract
            if aggr_contract:
                st.session_state.global_aggressive = aggr_contract
            if spec_contract:
                st.session_state.global_speculative = spec_contract
            
            vix_value = get_vix()
            atr_val, atr_pct_stored = calculate_atr(hist)
            rsi_val_stored = calculate_rsi(hist)
            
            st.session_state.saved_rsi = rsi_val_stored
            st.session_state.saved_atr_pct = atr_pct_stored
            st.session_state.saved_vix = vix_value
            st.session_state.saved_atr_trend = atr_pct_stored > 1.5
            st.session_state.saved_vix_trend = vix_value > 20
            
            sentiment_data_stored = getattr(st.session_state, 'current_sentiment', None)
            saved_sentiment_score = sentiment_data_stored.get('sentiment_score', 0) if sentiment_data_stored else 0
            st.session_state.saved_sentiment_score = saved_sentiment_score
            
            path_icon, path_text = calculate_path_expectation(
                st.session_state.saved_rsi,
                st.session_state.saved_sentiment_score,
                st.session_state.saved_atr_trend,
                st.session_state.saved_vix_trend
            )
            st.session_state.saved_path_icon = path_icon
            st.session_state.saved_path_text = path_text

    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")

    st.rerun()

# ========================
# TRADING RECOMMENDATION ENGINE (SHARED)
# ========================
import os as _os, sys as _sys
_APP_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _APP_DIR not in _sys.path:
    _sys.path.insert(0, _APP_DIR)

try:
    from analysis_engine import get_trading_recommendation, resolve_run_mode
except Exception as _ae_err:
    def get_trading_recommendation(data, cfg: AnalyzerConfig = AnalyzerConfig()):
        raise RuntimeError(
            f"analysis_engine.get_trading_recommendation failed to import ({_ae_err}). "
            f"Ensure analysis_engine.py is committed at repo root alongside analyzerv1.py."
        ) from _ae_err


# ========================
# MAIN CONTENT - REORDERED TABS (Step 6)
# ========================
t_dashboard, t_analysis, t_quant, t_tech, t_ai, t_edu = st.tabs([
    "📊 Dashboard",
    "🔬 Analysis", 
    "🔬 Quant Analytics",
    "📊 Technical",
    "🤖 AI Research",
    "📖 Strategy Guide"
])

# ========================
# DASHBOARD TAB
# ========================
with t_dashboard:
    current_price = 0
    current_rsi = 50.0
    current_iv_pct = 0
    current_hv = 0
    current_iv_hv_spread = 0
    current_beta = 1.0
    current_pcr = 0.5
    current_ema_status = "Neutral"
    current_bollinger_pos = 50
    current_term_structure = "Neutral"
    bollinger_pos = 50
    market_verdict = "N/A"
    market_confidence = 0
    pc_ratio = 0.5
    weighted_verdict = "N/A"
    weighted_confidence = 0
    vix = 15

    mode_label = "PROXY_MODE (Neutral sentiment/PCR defaults)" if cfg.proxy_mode else "LIVE_CATALYSTS"
    st.caption(f"Run Mode: **{mode_label}** | BOUNCE_BUY: **{'ON' if cfg.enable_bounce_buy else 'OFF'}** | Exit alarms required before entry.")
    
    if st.session_state.price and st.session_state.expiries:
        S = st.session_state.price
        st.header(f"📊 Trading Dashboard - {st.session_state.stock_name} ({st.session_state.current_ticker})")
        
        col_p, col_t = st.columns(2)
        col_p.metric("Current Underlying Price", f"${S:.2f}")
        col_t.metric("20-Day Baseline Trend", st.session_state.trend, f"{st.session_state.pct_change:.1f}%")
        st.divider()
        
        vix = get_vix()
        hist_data = st.session_state.hist_data
        
        try:
            atr_val, atr_pct = calculate_atr(hist_data)
            rsi_val = calculate_rsi(hist_data)
            hv_val = calculate_hv(hist_data)
        except:
            atr_val, atr_pct = 0.0, 0.0
            rsi_val = 50.0
            hv_val = 0.0

        sentiment_data = getattr(st.session_state, 'current_sentiment', None)
        sentiment_score = sentiment_data.get('sentiment_score', 0) if sentiment_data else 0
        if not sentiment_data:
            st.caption("💡 Run AI Research in the AI tab for sentiment analysis")
        
        current_expiry = st.session_state.last_selected_expiry if st.session_state.last_selected_expiry else (st.session_state.expiries[0] if st.session_state.expiries else None)
        
        try:
            from analysis_engine import fetch_options_metrics as _ae_fetch_options_metrics
            _opt_metrics = _ae_fetch_options_metrics(
                st.session_state.current_ticker,
                S,
                hv20_pct=hv_val,
                expiry=current_expiry,
            ) or {}
        except Exception:
            _opt_metrics = {}

        if _opt_metrics.get("atm_iv") is not None:
            current_iv = float(_opt_metrics["atm_iv"])
        elif current_expiry:
            calls_df, _ = get_cached_option_chain(st.session_state.current_ticker, current_expiry)
            if calls_df is not None and not calls_df.empty:
                atm_idx = (calls_df['strike'] - S).abs().argsort()[:1]
                current_iv = float(calls_df.iloc[atm_idx]['impliedVolatility'].iloc[0]) if not calls_df.empty else 0.35
            else:
                current_iv = 0.35
        else:
            current_iv = 0.35

        if "iv_hv_spread" in _opt_metrics and _opt_metrics["iv_hv_spread"] is not None:
            iv_hv_spread = float(_opt_metrics["iv_hv_spread"])
        else:
            iv_hv_spread, _ = calculate_iv_hv_spread(current_iv, hv_val)

        if "pcr" in _opt_metrics and _opt_metrics["pcr"] is not None:
            pc_ratio = float(_opt_metrics["pcr"])
        else:
            pc_ratio = 0.5
            try:
                _pcr_val, _, _, _, _ = calculate_put_call_ratio(st.session_state.current_ticker, current_expiry)
                if _pcr_val is not None:
                    pc_ratio = float(_pcr_val)
            except Exception:
                pc_ratio = 0.5

        try:
            curr, prev = get_technicals(hist_data.copy())
        except Exception:
            curr, prev = {}, {}
        if 'ema8' in curr and 'ema20' in curr and pd.notna(curr['ema8']) and pd.notna(curr['ema20']):
            ema_status = "Bullish Cross" if curr['ema8'] > curr['ema20'] else "Bearish Separation"
        else:
            ema_status = "Neutral"
        term_structure = "Neutral"

        try:
            beta, _ = calculate_beta(st.session_state.current_ticker)
        except Exception:
            beta = 1.0

        try:
            if current_expiry:
                _c_df, _p_df = get_cached_option_chain(st.session_state.current_ticker, current_expiry)
                if _c_df is not None and not _c_df.empty:
                    skew, _ = calculate_skew(_c_df, _p_df if _p_df is not None else pd.DataFrame(), S)
                else:
                    skew = 0.0
            else:
                skew = 0.0
        except Exception:
            skew = 0.0

        earnings_date = get_earnings_date(st.session_state.current_ticker)
        if earnings_date is not None:
            _ed_obj = earnings_date if hasattr(earnings_date, "year") else pd.to_datetime(earnings_date, errors="coerce").date()
            earnings_date = _ed_obj if pd.notna(_ed_obj) else None
        days_to_earnings = (earnings_date - datetime.now().date()).days if earnings_date else None

        st.divider()
        st.subheader("🌍 Market Context")
        macro_data = get_macro_data()
        sector, industry = get_sector_for_ticker(st.session_state.current_ticker)
        
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("VIX (Fear Index)", f"{macro_data.get('vix', 15):.1f}", delta=macro_data.get('regime', 'Neutral'))
            if macro_data.get('spy_change_5d') is not None:
                spy_color = "normal" if macro_data['spy_change_5d'] >= 0 else "inverse"
                st.metric("SPY (5-Day)", f"${macro_data.get('spy_price', 0):.2f}", delta=f"{macro_data.get('spy_change_5d', 0):+.1f}%", delta_color=spy_color)
        with col_m2:
            st.metric("Sector", sector)
            st.metric("Industry", industry)
            if macro_data.get('sector_data'):
                for sector_name, data in macro_data['sector_data'].items():
                    if sector_name in ["Semiconductors", "Technology", "Quantum/Computing"]:
                        delta_color = "normal" if data['change_5d'] >= 0 else "inverse"
                        st.metric(f"{sector_name} (5D)", f"{data['change_5d']:+.1f}%", delta_color=delta_color)
        with col_m3:
            if earnings_date:
                if days_to_earnings < 0:
                    st.metric("📅 Next Earnings", "Recently passed")
                elif days_to_earnings < 7:
                    st.warning(f"⚠️ Earnings in {days_to_earnings} days")
                    st.metric("📅 Next Earnings", f"In {days_to_earnings} days", delta="HIGH RISK")
                else:
                    st.metric("📅 Next Earnings", f"In {days_to_earnings} days", delta=f"{earnings_date.strftime('%b %d')}")
            else:
                st.metric("📅 Next Earnings", "N/A")
            if st.button("📰 Market Events", use_container_width=True):
                events = get_market_events_today()
                if events:
                    with st.expander("📰 Top Market Headlines", expanded=True):
                        for article in events[:3]:
                            headline = article.get('headline', '')
                            if len(headline) > 80:
                                headline = headline[:80] + "..."
                            st.write(f"• {headline}")
                            st.caption(f"  Source: {article.get('source', 'Unknown')}")
                else:
                    st.info("No market events found")

        st.divider()
        st.subheader("🎯 Market Verdict")
        strict_verdict, strict_passed, strict_confidence = calculate_strict_verdict(
            vix, rsi_val, iv_hv_spread, days_to_earnings, sentiment_score
        )
        weighted_verdict, weighted_confidence = calculate_weighted_verdict(
            vix, rsi_val, iv_hv_spread, sentiment_score, skew, beta
        )
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            st.metric("STRICT (4/5 Conditions)", strict_verdict, delta=f"{strict_passed}/5 conditions met")
            st.caption(f"Confidence: {strict_confidence:.0f}%")
        with col_v2:
            st.metric("WEIGHTED (PhD Model)", weighted_verdict, delta=f"{weighted_confidence:.0f}% confidence")
        if (
            ("BUY" in str(strict_verdict) or "BUY" in str(weighted_verdict))
            and "decision" in locals()
            and decision.get("signal_bucket") == "SELL"
        ):
            st.info("ℹ️ **Veto Active:** Momentum/vol verdicts are BUY, but the gated Decision Engine returned **🔴 AVOID** (check EMA separation, PCR, and net score below).")
            st.caption("Factors: VIX 20%, RSI 15%, IV/HV 20%, Sentiment 20%, Skew 15%, Beta 10%")

        st.divider()
        st.subheader("📅 Upcoming Events (Next 10 Days)")
        economic_events = get_economic_events(days_ahead=10)
        upcoming_earnings = get_upcoming_earnings(st.session_state.current_ticker, days_ahead=10)
        if economic_events or upcoming_earnings:
            if economic_events:
                for event in economic_events[:8]:
                    days_until = event.get('days_until', 0)
                    impact = event.get('impact', 'Low')
                    event_name = event.get('event', 'Unknown Event')
                    icon = "🔴" if impact == 'High' else ("🟡" if impact == 'Medium' else "🟢")
                    bg_color = "rgba(220, 53, 69, 0.1)" if impact == 'High' else ("rgba(255, 193, 7, 0.1)" if impact == 'Medium' else "rgba(40, 167, 69, 0.1)")
                    days_text = "TODAY" if days_until == 0 else f"{days_until} days"
                    border_hex = '#dc3545' if impact == 'High' else ('#ffc107' if impact == 'Medium' else '#28a745')
                    st.markdown(
                        f'<div style="border-left: 4px solid {border_hex}; '
                        f'padding: 8px 12px; margin: 4px 0; background-color: {bg_color}; border-radius: 4px;">'
                        f'<span style="font-weight:600;">{icon} {event_name}</span>'
                        f'<span style="margin-left: 15px; font-size:0.85rem; opacity:0.8;">📅 {days_text}</span>'
                        f'<span style="margin-left: 10px; font-size:0.8rem; background: rgba(0,0,0,0.1); padding: 0 8px; border-radius: 10px;">{impact} Impact</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            if upcoming_earnings:
                days_until = upcoming_earnings.get('days_until', 0)
                days_text = "TODAY" if days_until == 0 else f"{days_until} days"
                st.warning(f"🔴 **EARNINGS** for {st.session_state.current_ticker} in {days_text} - HIGH VOLATILITY EXPECTED")
        else:
            st.info("No major economic events detected in the next 10 days")

        st.divider()
        st.subheader("📈 Price & Technical Chart")
        hist_chart = hist_data.copy()
        hist_chart['ema8'] = hist_chart['Close'].ewm(span=8, adjust=False).mean()
        hist_chart['ema20'] = hist_chart['Close'].ewm(span=20, adjust=False).mean()
        hist_chart['sma20'] = hist_chart['Close'].rolling(window=20).mean()
        hist_chart['std20'] = hist_chart['Close'].rolling(window=20).std()
        hist_chart['upper'] = hist_chart['sma20'] + (hist_chart['std20'] * 2)
        hist_chart['lower'] = hist_chart['sma20'] - (hist_chart['std20'] * 2)
        show_bb = st.checkbox("Show Bollinger Bands", value=False)
        chart_cols = ['Close', 'ema8', 'ema20'] + (['upper', 'lower'] if show_bb else [])
        st.line_chart(hist_chart[chart_cols])

        st.divider()
        st.subheader("🎯 Trading Decision Framework")
        current_price = S
        current_iv_pct = current_iv * 100 if current_iv else 0
        current_hv = hv_val
        bollinger_pos = ((S - curr['lower']) / (curr['upper'] - curr['lower'])) * 100 if 'lower' in curr and 'upper' in curr else 50
        market_verdict = weighted_verdict
        market_confidence = weighted_confidence

        atm_strike = atm_entry = atm_target = atm_stop = None
        if current_expiry:
            calls_df, _ = get_cached_option_chain(st.session_state.current_ticker, current_expiry)
            if calls_df is not None and not calls_df.empty:
                atm_idx = (calls_df['strike'] - S).abs().argsort()[:1]
                atm_row = calls_df.iloc[atm_idx].iloc[0]
                atm_strike = atm_row['strike']
                atm_entry = (atm_row['bid'] + atm_row['ask']) / 2 if atm_row['bid'] > 0 else atm_row['lastPrice']
                atm_target = atm_entry * (1 + profit_target_pct / 100)
                atm_stop = atm_entry * (1 - stop_loss_pct / 100)

        _close_s = hist_data['Close'].dropna() if (hist_data is not None and not hist_data.empty and 'Close' in hist_data) else pd.Series(dtype=float)
        sma_200 = float(_close_s.rolling(200, min_periods=200).mean().iloc[-1]) if len(_close_s) >= 200 else None
        above_sma_200 = (S > sma_200) if sma_200 is not None else None
        dist_sma_200_pct = round(((S - sma_200) / sma_200) * 100.0, 2) if sma_200 else None
        _high_52w = float(hist_data['High'].tail(252).max()) if (hist_data is not None and not hist_data.empty and 'High' in hist_data) else S
        _dist_high_52w_pct = round(((S - _high_52w) / _high_52w) * 100.0, 2) if _high_52w else None
        _vol_20_avg = float(hist_data['Volume'].tail(20).mean()) if (hist_data is not None and not hist_data.empty and 'Volume' in hist_data) else 0.0
        vol_ratio_20d = round(float(hist_data['Volume'].iloc[-1]) / _vol_20_avg, 2) if (_vol_20_avg > 0 and 'Volume' in hist_data) else None
        extended_no_vol_confirm = bool(
            above_sma_200
            and _dist_high_52w_pct is not None and _dist_high_52w_pct >= -3.0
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

        decision_data = {
            'price': S, 'rsi': rsi_val, 'iv_hv_spread': iv_hv_spread, 'pcr': pc_ratio if pc_ratio else 0.5,
            'beta': beta, 'ema_status': ema_status, 'bollinger_pos': bollinger_pos,
            'term_structure': term_structure if term_structure else "Neutral",
            'market_verdict': weighted_verdict, 'market_confidence': weighted_confidence,
            'atm_strike': atm_strike, 'atm_entry': atm_entry, 'atm_target': atm_target, 'atm_stop': atm_stop,
            'vix': vix, 'atr_pct': atr_pct, 'economic_events': economic_events, 'upcoming_earnings': upcoming_earnings,
            'earnings_date': earnings_date.isoformat() if earnings_date else None,
            'sma_200': round(sma_200, 2) if sma_200 is not None else None,
            'above_sma_200': above_sma_200, 'dist_sma_200_pct': dist_sma_200_pct,
            'vol_ratio_20d': vol_ratio_20d, 'extended_no_vol_confirm': extended_no_vol_confirm, 'gate_status': gate_status,
        }
        st.session_state['ema_status'] = ema_status

        decision = apply_two_key_gate_alignment(
            decision=get_trading_recommendation(decision_data, cfg),
            decision_data=decision_data, cfg=cfg, gate_status=gate_status,
            ema_status=ema_status, sentiment_data=sentiment_data, sentiment_score=sentiment_score, spot_price=S,
        )

        color_map = {'green': '#28a745', 'orange': '#ff9800', 'red': '#dc3545'}
        bg_color_map = {'green': 'rgba(40, 167, 69, 0.15)', 'orange': 'rgba(255, 152, 0, 0.15)', 'red': 'rgba(220, 53, 69, 0.15)'}
        rec_color = decision.get('rec_color', 'orange') if decision.get('rec_color') in color_map else 'orange'
        decision.setdefault('summary', decision.get('gate_reason', 'Gated two-key evaluation'))
        decision.setdefault('confidence', 50)
        decision.setdefault('regime', 'GATED')
        decision.setdefault('entry_zone_low', S * 0.97)
        decision.setdefault('entry_zone_high', S * 0.99)
        decision.setdefault('stop_loss', S * 0.93)
        decision.setdefault('target_price', S * 1.08)
        decision.setdefault('target_percent', 8.0)
        decision.setdefault('position_size', 'NONE')
        decision.setdefault('position_emoji', '⏸️')
        decision.setdefault('signal_type', decision.get('signal_bucket', 'WATCH'))
        decision.setdefault('alloc_usd', 0.0)
        decision.setdefault('est_shares', 0)
        decision.setdefault('proxy_mode', bool(cfg.proxy_mode))

        st.markdown(
            f'<div style="border: 2px solid {color_map[rec_color]}; padding: 20px; border-radius: 10px; background-color: {bg_color_map[rec_color]}; margin-bottom: 15px;">'
            f'<h3 style="margin:0; color:{color_map[rec_color]};">{decision["recommendation"]}</h3>'
            f'<p style="margin:5px 0 0 0; font-size:1.1rem;">{decision["summary"]}</p>'
            f'<p style="margin:2px 0 0 0; font-size:0.85rem; opacity:0.7;">Confidence: {decision["confidence"]}% | Regime: {decision["regime"]}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_q1, col_q2, col_q3, col_q4 = st.columns(4)
        col_q1.metric("📊 Market Environment", f"{market_verdict}", delta=f"{market_confidence:.0f}% confidence")
        col_q2.metric("🎯 Entry Zone", f"${decision['entry_zone_low']:.2f} - ${decision['entry_zone_high']:.2f}")
        col_q3.metric("🛑 Stop Loss", f"${decision['stop_loss']:.2f}")
        col_q4.metric("🎯 Target", f"${decision['target_price']:.2f}", delta=f"{decision['target_percent']:.1f}% upside")

        alarm_status = "Required (Set Stop & Profit Alarms)" if cfg.require_exit_alarms else "Optional"
        _eff_run_mode = decision.get('run_mode', 'PROXY_MODE' if decision['proxy_mode'] else 'LIVE_CATALYSTS')
        st.caption(
            f"💵 Planned Stock Budget: **${decision['alloc_usd']:.2f}** ({decision['position_size']}) | "
            f"Est. Shares (at spot): **{decision['est_shares']}** | "
            f"Exit Alarms: **{alarm_status}** | Run Mode: **{_eff_run_mode}**"
        )
    else:
        st.info("👈 Analyze a ticker to see the Dashboard")

# ========================
# ANALYSIS TAB
# ========================
with t_analysis:
    if st.session_state.price and st.session_state.expiries:
        S = st.session_state.price
        st.header(f"🔬 Analysis - {st.session_state.stock_name} ({st.session_state.current_ticker})")
        st.info("Select Conservative, Aggressive, or Speculative below to inspect contracts for the chosen expiry.")
    else:
        st.info("👈 Enter a ticker in the sidebar and click 'Analyze Options Structure' to see the analysis.")

# ========================
# QUANT ANALYTICS TAB
# ========================
with t_quant:
    if st.session_state.price and st.session_state.expiries:
        st.header("🔬 Quantitative Analytics")
        st.info("Use the Dashboard and Analysis tabs for live gated setups; chain metrics update on ticker refresh.")
    else:
        st.info("👈 Analyze a ticker to see quant analytics")

# ========================
# TECHNICAL ANALYSIS TAB
# ========================
with t_tech:
    if st.session_state.price and not st.session_state.hist_data.empty:
        S = st.session_state.price
        st.subheader("Momentum & Volatility Health")
        atr_val, atr_pct = calculate_atr(st.session_state.hist_data)
        rsi_val = calculate_rsi(st.session_state.hist_data)
        hv_val = calculate_hv(st.session_state.hist_data)
        c1, c2, c3 = st.columns(3)
        c1.metric("ATR (14d)", f"${atr_val:.2f}", delta=f"{atr_pct:.1f}% of price")
        c2.metric("RSI (14d)", f"{rsi_val:.1f}")
        c3.metric("Historical Vol (20d)", f"{hv_val:.1f}%")
    else:
        st.info("👈 Analyze a ticker to see technical analysis")

# ========================
# AI RESEARCH TAB
# ========================
with t_ai:
    if st.session_state.current_ticker:
        st.header("🤖 AI Research")
        if st.button("🔄 Refresh AI Analysis", use_container_width=True):
            st.session_state.ai_brief = get_ai_research(st.session_state.current_ticker)
        if st.session_state.ai_brief:
            st.markdown(st.session_state.ai_brief)
    else:
        st.info("👈 Analyze a ticker to get AI research and chat")

# ========================
# STRATEGY GUIDE
# ========================
with t_edu:
    st.header("📖 Complete Strategy Guide & Indicator Dictionary")
    st.warning("**⚠️ Remember:** Always size positions appropriately and set stop-loss / profit-booking alarms.")
