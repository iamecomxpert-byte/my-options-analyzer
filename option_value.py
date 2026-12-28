"""Expected result of buying a call option, holding it, and selling at a target, a stop or a time limit.

Result = the average of every possible outcome (target first, stop first, or neither by the
holding limit), minus the bid-ask spread.

How it works: the stock moves up, stays level or moves down each trading day. The option is
re-priced after each day, and sold as soon as it reaches the target or the stop. The stock is
given no upward or downward view beyond the interest rate, so the result is above zero only
when the option is cheap for how much the stock usually moves. It does not predict winners.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

TRADING_DAYS = 252
MAX_HOLD_DAYS = 45


def holding_days(days_to_expiry: int) -> int:
    """The app's existing holding limit: 40% of the time left, up to 45 days."""
    return max(1, min(int(days_to_expiry * 0.4), MAX_HOLD_DAYS))


def cautious_volatility(close) -> float | None:
    """Yearly volatility: the lower of the last 20 days and the last year. None if there is too little history."""
    returns = np.diff(np.log(np.asarray(close.dropna(), dtype=float)))
    if len(returns) < 60:
        return None
    vol = min(returns[-20:].std(ddof=1), returns[-TRADING_DAYS:].std(ddof=1)) * np.sqrt(TRADING_DAYS)
    return float(vol) if np.isfinite(vol) and vol > 0 else None


def call_price(stock, strike, years, vol, rate):
    """Black-Scholes price of a call."""
    root = vol * np.sqrt(years)
    d1 = (np.log(stock / strike) + (rate + vol * vol / 2) * years) / root
    return stock * norm.cdf(d1) - strike * np.exp(-rate * years) * norm.cdf(d1 - root)


def expected_result(stock, strike, days_to_expiry, bid, ask, stock_vol, rate, target_pct, stop_pct) -> dict | None:
    """Return the expected result per share, or None when it can't be worked out from live quotes.

    ev          expected profit or loss per share, after the spread (x100 for one contract)
    ev_pct      the same, as a share of the option's price
    p_target    chance the target comes first
    p_stop      chance the stop comes first
    p_neither   chance the holding limit comes first
    """
    values = (stock, strike, days_to_expiry, bid, ask, stock_vol, rate, target_pct, stop_pct)
    if any(v is None or not np.isfinite(v) for v in values):
        return None
    if min(stock, strike, bid, ask, stock_vol, target_pct, stop_pct) <= 0 or ask < bid or days_to_expiry < 2:
        return None

    entry, years = (bid + ask) / 2, days_to_expiry / 365
    try:
        # The volatility that makes the model agree with the real option price
        option_vol = brentq(lambda v: call_price(stock, strike, years, v, rate) - entry, 0.01, 5.0)
    except ValueError:
        return None

    hold = holding_days(days_to_expiry) / 365
    steps = max(1, round(hold * TRADING_DAYS))
    dt = hold / steps
    dx = stock_vol * np.sqrt(3 * dt)
    drift = rate - stock_vol**2 / 2
    spread_out = (stock_vol**2 * dt + (drift * dt) ** 2) / dx**2
    lean = drift * dt / dx
    up, down, level = (spread_out + lean) / 2, (spread_out - lean) / 2, 1 - spread_out
    if min(up, down, level) < 0:
        return None

    prices = stock * np.exp(np.arange(-steps, steps + 1) * dx)
    chance = np.zeros(2 * steps + 1)
    chance[steps] = 1.0
    p_target = p_stop = p_neither = average = 0.0
    for day in range(1, steps + 1):
        moved = level * chance
        moved[1:] += up * chance[:-1]
        moved[:-1] += down * chance[1:]
        option = call_price(prices, strike, years - day * dt, option_vol, rate)
        hit_target = option >= entry * (1 + target_pct / 100)
        hit_stop = option <= entry * (1 - stop_pct / 100)
        sold = hit_target | hit_stop
        p_target += moved[hit_target].sum()
        p_stop += moved[hit_stop].sum()
        if day == steps:
            p_neither = moved[~sold].sum()
            sold = np.ones_like(sold)
        average += (moved * (option * np.exp(-rate * day * dt) - entry))[sold].sum()
        chance = np.where(sold, 0.0, moved)

    ev = float(average - (ask - bid))
    return {
        "ev": ev, "ev_pct": ev / entry,
        "p_target": float(p_target), "p_stop": float(p_stop), "p_neither": float(p_neither),
    }


def best_by_result(contracts: list[dict]) -> dict | None:
    """The contract with the best result for the money paid. Ones without a live quote don't count."""
    rated = [c for c in contracts if c.get("ev") is not None]
    return max(rated, key=lambda c: c["ev_pct"]) if rated else None


def describe_result(contract: dict) -> str:
    """The expected result for one contract (100 shares), in plain words."""
    if contract.get("ev") is None:
        return "No live quote"
    dollars = round(contract["ev"] * 100)
    return f"{'-' if dollars < 0 else '+'}${abs(dollars):,}"
