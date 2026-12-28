"""Picks one call option for a stock and works out its cost, exit date and possible results.

The rules are the ones that did best in past-price tests (about 300 US companies, 2006 to 2026):
buy a call that expires in about a year, with a strike below today's price (delta about 0.70),
use no profit target and no stop, and sell 30 days before it expires. Past option prices were
modelled, not real, so the results are an estimate. The whole cost can be lost.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

TARGET_DAYS, MIN_DAYS, MAX_DAYS = 365, 270, 450  # days to expiry
SELL_BEFORE_DAYS = 30                            # sell this many days before expiry
DELTA_LOW, DELTA_HIGH = 0.60, 0.80                # the strike closest to 0.70 is picked
MAX_SPREAD = 0.10                                # widest bid-ask gap allowed, as a share of the price
STOCK_MOVES = (-20, -10, 0, 10, 20, 40)          # % moves shown in the results table


def _d1(stock, strike, years, vol, rate, dividend):
    return (np.log(stock / strike) + (rate - dividend + vol * vol / 2) * years) / (vol * np.sqrt(years))


def call_price(stock, strike, years, vol, rate, dividend=0.0):
    """Black-Scholes price of a call. `dividend` is the stock's yearly dividend as a share of its price."""
    d1 = _d1(stock, strike, years, vol, rate, dividend)
    return (stock * np.exp(-dividend * years) * norm.cdf(d1)
            - strike * np.exp(-rate * years) * norm.cdf(d1 - vol * np.sqrt(years)))


def pick_expiry(days_by_expiry: dict) -> str | None:
    """The expiry closest to a year away, or None when none is between 9 and 15 months."""
    fits = {e: d for e, d in days_by_expiry.items() if MIN_DAYS <= d <= MAX_DAYS}
    return min(fits, key=lambda e: abs(fits[e] - TARGET_DAYS)) if fits else None


def rate_contract(stock, strike, days, bid, ask, rate, dividend=0.0) -> dict | None:
    """Cost and delta for one contract, from its live quote. None without a usable quote."""
    values = (stock, strike, days, bid, ask, rate, dividend)
    if any(v is None or not np.isfinite(v) for v in values):
        return None
    if min(stock, strike, bid, ask) <= 0 or ask < bid or days < 2:
        return None
    mid, years = (bid + ask) / 2, days / 365
    try:
        # The volatility that makes the model agree with the real option price
        vol = brentq(lambda v: call_price(stock, strike, years, v, rate, dividend) - mid, 0.01, 5.0)
    except ValueError:
        return None
    delta = np.exp(-dividend * years) * norm.cdf(_d1(stock, strike, years, vol, rate, dividend))
    return {
        "stock": float(stock), "strike": float(strike), "days": int(days), "bid": float(bid), "ask": float(ask),
        "mid": float(mid), "rate": float(rate), "option_vol": float(vol), "true_delta": float(delta), "dividend": float(dividend),
        "cost": float(ask) * 100, "spread_share": float((ask - bid) / mid),
    }


def pick_contract(contracts: list, low=DELTA_LOW, high=DELTA_HIGH) -> dict | None:
    """The contract closest to the middle of the delta range. One with a narrow bid-ask gap comes first."""
    fits = [c for c in contracts if c and low <= c["true_delta"] <= high]
    return min(fits, key=lambda c: (c["spread_share"] > MAX_SPREAD, abs(c["true_delta"] - (low + high) / 2))) if fits else None


def holding_days(days_to_expiry: int) -> int:
    """Days until the planned sale, 30 days before expiry."""
    return max(1, days_to_expiry - SELL_BEFORE_DAYS)


def results_at_sale(contract: dict) -> list[tuple[int, float]]:
    """(stock move in %, profit or loss in dollars for one contract) on the planned sale date.

    You buy at the ask and sell at the bid. Option volatility is assumed to stay the same.
    """
    left = (contract["days"] - holding_days(contract["days"])) / 365
    half_gap = contract["spread_share"] / 2
    results = []
    for move in STOCK_MOVES:
        price = call_price(contract["stock"] * (1 + move / 100), contract["strike"], max(left, 1e-6),
                           contract["option_vol"], contract["rate"], contract["dividend"])
        results.append((move, float(price * (1 - half_gap) * 100 - contract["cost"])))
    return results


def option_action(contract: dict | None, stock_is_buy: bool, limit: float) -> tuple[str, str]:
    """(action, reason) for the picked option. It is a BUY only when the stock is a BUY today."""
    if contract is None:
        return "NO OPTION TODAY", "No call between 9 and 15 months out has a live price and the right strike."
    if not stock_is_buy:
        return "DON'T BUY YET", "The stock isn't a BUY today, so this is for reference only."
    if contract["spread_share"] > MAX_SPREAD:
        return "DON'T BUY", f"The gap between the buying and selling price is {contract['spread_share']:.0%}, which costs too much."
    if contract["cost"] > limit:
        return "TOO EXPENSIVE", f"One contract costs ${contract['cost']:,.0f}, above your limit of ${limit:,.0f} for one option."
    return "BUY 1 CONTRACT", f"The stock is a BUY today and one contract fits your limit of ${limit:,.0f}."
