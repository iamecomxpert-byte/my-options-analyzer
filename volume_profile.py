"""Volume profile for the Dashboard tab: how many shares changed hands at each price lately.

Information only. Nothing here feeds the BUY rule, the score, the emails or the sheet. Past tests (1 January 2027)
found that it did not improve the BUY rule.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from strategy_summary import INK

DAYS = 63  # about three months of trading
BARS = 40  # price steps between the lowest and highest price
SHARE = 0.70  # the usual "value area": the prices that hold 70% of the shares traded
HEIGHT = 380


def build_profile(bars: pd.DataFrame, days: int = DAYS) -> dict | None:
    """Spread each bar's volume evenly from its low to its high, then add up the shares at each price step."""
    if bars is None or bars.empty or not {"High", "Low", "Close", "Volume"} <= set(bars.columns):
        return None
    bars = bars.dropna(subset=["High", "Low", "Close", "Volume"])
    dates = bars.index.date
    used = sorted(set(dates))[-days:]
    if not used:
        return None
    bars = bars[dates >= used[0]]
    closes = bars["Close"].groupby(bars.index.date).last()
    bars = bars[bars["Volume"] > 0]
    if bars.empty:
        return None
    low, high, volume = (bars[c].to_numpy(float) for c in ("Low", "High", "Volume"))
    bottom, top = low.min(), high.max()
    if not top > bottom:
        return None
    edges = np.linspace(bottom, top, BARS + 1)
    width = edges[1] - edges[0]
    # A bar with no range still needs a sliver of height, so that its shares land in one step
    spread = np.maximum(high - low, width * 1e-6)
    low = np.minimum(low, top - spread)
    overlap = np.minimum(low + spread, edges[1:, None]) - np.maximum(low, edges[:-1, None])
    shares = (np.clip(overlap, 0, None) / spread * volume).sum(axis=1)

    # Start at the busiest price and keep adding the busier neighbour until 70% of the shares are inside
    first = last = busiest = int(shares.argmax())
    inside = shares[busiest]
    while inside < SHARE * shares.sum() and (first > 0 or last < BARS - 1):
        below = shares[first - 1] if first > 0 else -1
        above = shares[last + 1] if last < BARS - 1 else -1
        if above >= below:
            last, inside = last + 1, inside + above
        else:
            first, inside = first - 1, inside + below
    steps = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "share": shares / shares.sum() * 100})
    steps["inside"] = (steps.index >= first) & (steps.index <= last)
    return {
        "steps": steps, "closes": closes, "days": len(closes),
        "busiest": (edges[busiest] + edges[busiest + 1]) / 2, "low": edges[first], "high": edges[last + 1],
    }


def describe(ticker: str, price: float, profile: dict) -> str:
    """Where today's price sits, in one or two plain sentences."""
    place = "above" if price > profile["high"] else "below" if price < profile["low"] else "inside"
    return (
        f"{ticker} is at ${price:,.2f}, {place} the ${profile['low']:,.2f} to ${profile['high']:,.2f} range where about 70% "
        f"of its shares traded in the last {profile['days']} trading days. The busiest price was about ${profile['busiest']:,.2f}."
    )


def draw(profile: dict) -> tuple[alt.LayerChart, alt.LayerChart]:
    """The price line and the shares traded at each price, on the same price scale."""
    steps = profile["steps"]
    gap = (steps["to"].iloc[0] - steps["from"].iloc[0]) * 0.14
    steps = steps.assign(y=steps["from"] + gap, y2=steps["to"] - gap, zero=0.0)
    closes = pd.DataFrame({"date": pd.to_datetime([str(d) for d in profile["closes"].index]), "close": profile["closes"].to_numpy()})
    scale = alt.Scale(domain=[float(steps["from"].iloc[0]), float(steps["to"].iloc[-1])], nice=False, zero=False)
    axis = alt.Axis(format="$,.0f", grid=False, title=None, tickCount=6, labelFlush=False)
    dollars = lambda field, title: alt.Tooltip(f"{field}:Q", format="$,.2f", title=title)

    busiest = alt.Chart(pd.DataFrame({"y": [profile["busiest"]]})).mark_rule(color="#1b2422", tooltip=None).encode(y=alt.Y("y:Q", scale=scale))
    band = alt.Chart(pd.DataFrame({"y": [profile["low"]], "y2": [profile["high"]]})).mark_rect(color="#eaf0f5", tooltip=None).encode(
        y=alt.Y("y:Q", scale=scale, axis=axis), y2="y2:Q")
    line = alt.Chart(closes).mark_line(color=INK, strokeWidth=2, tooltip=None).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%-d %b", grid=False, tickCount=5)),
        y=alt.Y("close:Q", scale=scale, axis=axis))
    touch = alt.Chart(closes).mark_point(size=160, opacity=0).encode(
        x="date:T", y=alt.Y("close:Q", scale=scale),
        tooltip=[alt.Tooltip("date:T", format="%-d %b %Y", title="Date"), dollars("close", "Close")]).add_params(alt.selection_point(nearest=True, on="pointerover", clear="pointerout"))
    shares = alt.Chart(steps).mark_rect(cornerRadiusEnd=2).encode(
        x=alt.X("zero:Q", title=None, axis=alt.Axis(grid=False, tickCount=3, format=".0f", labelExpr="datum.label + '%'")), x2="share:Q",
        y=alt.Y("y:Q", scale=scale, axis=axis), y2="y2:Q",
        color=alt.Color("inside:N", scale=alt.Scale(domain=[True, False], range=[INK, "#b4bfbb"]), legend=None),
        tooltip=[dollars("from", "Price from"), dollars("to", "Price to"), alt.Tooltip("share:Q", format=".1f", title="% of shares")])
    return (band + busiest + line + touch).properties(height=HEIGHT), (shares + busiest).properties(height=HEIGHT)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_hourly(ticker: str) -> pd.DataFrame:
    try:
        return yf.Ticker(ticker).history(period="6mo", interval="60m")
    except Exception:
        return pd.DataFrame()


def show_volume_profile(ticker: str, price: float, daily: pd.DataFrame) -> None:
    """Draw the section. A failure here must never hide the rest of the dashboard."""
    st.markdown("#### Volume profile")
    try:
        profile, source = build_profile(fetch_hourly(ticker)), "hourly"
        if profile is None:
            profile, source = build_profile(daily), "daily"
        if profile is None:
            st.info("The volume profile isn't available because Yahoo sent no volume for this stock.")
            return
        st.write(describe(ticker, price, profile).replace("$", "\\$"))
        prices, shares = draw(profile)
        left, right = st.columns([2, 1])
        left.caption("Daily close. Shaded: the prices that hold 70% of the shares. Line across: the busiest price.")
        left.altair_chart(prices, use_container_width=True)
        right.caption("Share of all trading at each price.")
        right.altair_chart(shares, use_container_width=True)
        st.caption(
            f"Information only. It doesn't change the decision: in past tests it didn't improve the BUY rule. Estimated from Yahoo's {source} prices."
        )
    except Exception:
        st.info("The volume profile couldn't be drawn just now. The rest of the page isn't affected.")
