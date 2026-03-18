"""
data_loader.py — yfinance download with parquet caching.

Usage:
    from src.data_loader import load_spy
    df_1m = load_spy(interval="1m", force_download=False)
    df_5m = load_spy(interval="5m", force_download=False)
"""

from __future__ import annotations

import pathlib
import warnings

import pandas as pd
import yfinance as yf

DATA_RAW = pathlib.Path(__file__).parent.parent / "data" / "raw"
DATA_RAW.mkdir(parents=True, exist_ok=True)

# yfinance look-back limits per interval
_PERIOD = {
    "1m": "7d",
    "5m": "60d",
}


def load_spy(
    interval: str = "1m",
    force_download: bool = False,
    session_filter: bool = True,
) -> pd.DataFrame:
    """Download (or load cached) SPY OHLCV data.

    Parameters
    ----------
    interval : str
        Bar interval — "1m" (7-day history) or "5m" (60-day history).
    force_download : bool
        If True, re-download even if cache exists.
    session_filter : bool
        If True, keep only regular trading hours (09:30–16:00 ET).

    Returns
    -------
    pd.DataFrame
        DatetimeIndex (UTC-aware or tz-localized to America/New_York),
        columns: Open, High, Low, Close, Volume.
    """
    if interval not in _PERIOD:
        raise ValueError(f"interval must be one of {list(_PERIOD)}, got {interval!r}")

    cache_path = DATA_RAW / f"spy_{interval}.parquet"

    if cache_path.exists() and not force_download:
        df = pd.read_parquet(cache_path)
        print(f"[data_loader] Loaded from cache: {cache_path}  ({len(df):,} rows)")
        return df

    print(f"[data_loader] Downloading SPY {interval} bars from yfinance …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            "SPY",
            period=_PERIOD[interval],
            interval=interval,
            auto_adjust=True,
            progress=False,
        )

    if raw.empty:
        raise RuntimeError("yfinance returned empty DataFrame — check internet connection.")

    # Flatten MultiIndex columns that yfinance sometimes returns
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Localize to US/Eastern for session filtering
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("America/New_York")

    if session_filter:
        df = _filter_session(df)

    df = df.dropna(subset=["Close", "Volume"])
    df.to_parquet(cache_path)
    print(f"[data_loader] Saved to {cache_path}  ({len(df):,} rows)")
    return df


def _filter_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only 09:30–16:00 ET bars."""
    start = pd.Timestamp("09:30", tz="America/New_York").time()
    end = pd.Timestamp("16:00", tz="America/New_York").time()
    mask = (df.index.time >= start) & (df.index.time <= end)
    return df.loc[mask]
