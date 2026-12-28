from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

DEFAULT_CACHE_DIR = Path(".cache/ohlcv")


@dataclass
class TrendGateResult:
    ticker: str
    as_of_date: str | None
    bars_count: int
    close: float | None
    sma_200: float | None
    dist_sma_200_pct: float | None
    above_sma_200: bool | None
    high_52w: float | None
    dist_high_52w_pct: float | None
    vol_ratio_20d: float | None
    extended_no_vol_confirm: bool
    gate_status: str  # "PASS", "WAIT_FOR_CONFIRMATION", "BELOW_200SMA", "INSUFFICIENT_DATA"
    source: str  # "cache" or "yfinance"


def _cache_path(ticker: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    safe = "".join(c for c in ticker.upper() if c.isalnum() or c in ("-", ".", "_"))
    return cache_dir / f"{safe}_1d.json"


def fetch_daily_ohlcv(
    ticker: str,
    *,
    period: str = "2y",
    ttl_hours: float = 12.0,
    refresh_cache: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[pd.DataFrame, str]:
    """Fetch daily OHLCV with a persistent local JSON cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(ticker, cache_dir)
    now = datetime.now(timezone.utc)

    if not refresh_cache and path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(payload["fetched_at"])
            if now - fetched_at <= timedelta(hours=ttl_hours):
                df = pd.DataFrame(payload["rows"])
                if not df.empty:
                    df["Date"] = pd.to_datetime(df["Date"])
                    df = df.set_index("Date").sort_index()
                    return df, "cache"
        except Exception:
            pass  # Fall through to fresh download on corrupt/legacy cache

    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df is None or df.empty:
        return pd.DataFrame(), "yfinance"

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    rows = [
        {
            "Date": idx.strftime("%Y-%m-%d"),
            "Open": float(row["Open"]),
            "High": float(row["High"]),
            "Low": float(row["Low"]),
            "Close": float(row["Close"]),
            "Volume": float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0,
        }
        for idx, row in df.iterrows()
    ]
    path.write_text(
        json.dumps({"ticker": ticker.upper(), "fetched_at": now.isoformat(), "rows": rows}),
        encoding="utf-8",
    )
    return df, "yfinance"


def _round_or_none(val: float | None, ndigits: int = 2) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), ndigits)


def evaluate_trend_gates(
    ticker: str,
    *,
    near_high_pct: float = -3.0,
    min_vol_ratio: float = 1.15,
    ttl_hours: float = 12.0,
    refresh_cache: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Compute strict 200-day SMA, 52-week-high proximity, and volume confirmation."""
    df, source = fetch_daily_ohlcv(
        ticker,
        period="2y",
        ttl_hours=ttl_hours,
        refresh_cache=refresh_cache,
        cache_dir=cache_dir,
    )

    if df.empty or len(df) < 200:
        res = TrendGateResult(
            ticker=ticker.upper(),
            as_of_date=df.index[-1].strftime("%Y-%m-%d") if not df.empty else None,
            bars_count=len(df),
            close=_round_or_none(df["Close"].iloc[-1]) if not df.empty else None,
            sma_200=None,
            dist_sma_200_pct=None,
            above_sma_200=None,
            high_52w=None,
            dist_high_52w_pct=None,
            vol_ratio_20d=None,
            extended_no_vol_confirm=False,
            gate_status="INSUFFICIENT_DATA",
            source=source,
        )
        return asdict(res)

    close_series = df["Close"]
    sma_200_series = close_series.rolling(window=200, min_periods=200).mean()

    close_val = float(close_series.iloc[-1])
    sma_200_val = float(sma_200_series.iloc[-1]) if pd.notna(sma_200_series.iloc[-1]) else None

    window_252 = df.tail(252)
    high_52w_val = float(window_252["High"].max())
    dist_high_52w_pct = ((close_val - high_52w_val) / high_52w_val) * 100.0 if high_52w_val else None

    vol_20_avg = float(df["Volume"].tail(20).mean())
    last_vol = float(df["Volume"].iloc[-1])
    vol_ratio_20d = (last_vol / vol_20_avg) if vol_20_avg > 0 else None

    above_sma_200 = (close_val > sma_200_val) if sma_200_val is not None else None
    dist_sma_200_pct = (
        ((close_val - sma_200_val) / sma_200_val) * 100.0
        if (sma_200_val is not None and sma_200_val != 0)
        else None
    )

    near_highs = dist_high_52w_pct is not None and dist_high_52w_pct >= near_high_pct
    weak_volume = vol_ratio_20d is None or vol_ratio_20d < min_vol_ratio
    extended_no_vol_confirm = bool(above_sma_200 and near_highs and weak_volume)

    if above_sma_200 is False:
        gate_status = "BELOW_200SMA"
    elif extended_no_vol_confirm:
        gate_status = "WAIT_FOR_CONFIRMATION"
    else:
        gate_status = "PASS"

    res = TrendGateResult(
        ticker=ticker.upper(),
        as_of_date=df.index[-1].strftime("%Y-%m-%d"),
        bars_count=len(df),
        close=_round_or_none(close_val),
        sma_200=_round_or_none(sma_200_val),
        dist_sma_200_pct=_round_or_none(dist_sma_200_pct),
        above_sma_200=above_sma_200,
        high_52w=_round_or_none(high_52w_val),
        dist_high_52w_pct=_round_or_none(dist_high_52w_pct),
        vol_ratio_20d=_round_or_none(vol_ratio_20d),
        extended_no_vol_confirm=extended_no_vol_confirm,
        gate_status=gate_status,
        source=source,
    )
    return asdict(res)
