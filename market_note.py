"""The line about the S&P 500 at the top of the emails and the dashboard. Information only."""
import pandas as pd

from analysis_engine import market_is_up


def market_line(spy_returns: pd.Series) -> str:
    """One sentence on the S&P 500 fund (SPY) against its 200-day average, and what that means for BUYs."""
    up = market_is_up(spy_returns)
    if up is None:
        return "S&P 500: its 200-day average could not be checked, so no stock can be a BUY."
    level = (1 + spy_returns).cumprod()
    gap = abs(float(level.iloc[-1] / level.tail(200).mean() - 1) * 100)
    amount = f"{gap:.1f}%" if gap >= 0.05 else "less than 0.1%"
    if up:
        return f"S&P 500: {amount} above its 200-day average, so BUYs are allowed."
    return f"S&P 500: {amount} below its 200-day average, so no stock can be a BUY until it is back above."
