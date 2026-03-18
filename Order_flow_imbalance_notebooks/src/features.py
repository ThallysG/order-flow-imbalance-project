"""
features.py — OFI proxy, realized volatility, forward returns, normalization.

Usage:
    from src.features import build_features
    df_feat = build_features(df_ohlcv, vol_window=20, forward_k=1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
    vol_window: int = 20,
    forward_k: int = 1,
    normalize: bool = True,
) -> pd.DataFrame:
    """Compute OFI, realized vol, forward return, and optional z-score normalization.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with DatetimeIndex (America/New_York).
    vol_window : int
        Rolling window (bars) for realized volatility.
    forward_k : int
        Forward return horizon in bars.
    normalize : bool
        If True, z-score OFI and RealizedVol within each trading session.

    Returns
    -------
    pd.DataFrame
        Original columns plus:
        - LogReturn        : log(Close_t / Close_{t-1})
        - OFI              : sign(ΔClose) × Volume  (tick-rule proxy)
        - RealizedVol      : rolling std of LogReturn
        - ForwardReturn    : log(Close_{t+k} / Close_t)
        - OFI_norm         : session-z-scored OFI (if normalize=True)
        - RealizedVol_norm : session-z-scored RealizedVol (if normalize=True)
    """
    out = df.copy()

    # Log return
    out["LogReturn"] = np.log(out["Close"] / out["Close"].shift(1))

    # OFI proxy: tick-rule signed volume
    out["OFI"] = np.sign(out["Close"] - out["Close"].shift(1)) * out["Volume"]

    # Realized volatility: rolling std of log returns (annualized to daily would
    # need × sqrt(390) for 1m; here we keep raw for comparability)
    out["RealizedVol"] = out["LogReturn"].rolling(vol_window, min_periods=vol_window // 2).std()

    # Forward return
    out["ForwardReturn"] = np.log(out["Close"].shift(-forward_k) / out["Close"])

    if normalize:
        # Z-score within each trading date to remove intraday patterns
        date_col = out.index.date
        out["OFI_norm"] = out.groupby(date_col)["OFI"].transform(_zscore)
        out["RealizedVol_norm"] = out.groupby(date_col)["RealizedVol"].transform(_zscore)

    # Drop rows missing critical features (first few bars of each session,
    # last bar per session for forward return)
    required = ["LogReturn", "OFI", "RealizedVol", "ForwardReturn"]
    if normalize:
        required += ["OFI_norm", "RealizedVol_norm"]
    out = out.dropna(subset=required)

    return out


def _zscore(series: pd.Series) -> pd.Series:
    """Z-score a series; return NaN if std is zero."""
    mu = series.mean()
    sigma = series.std()
    if sigma == 0 or np.isnan(sigma):
        return pd.Series(np.nan, index=series.index)
    return (series - mu) / sigma


def session_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-session statistics for EDA."""
    df = df.copy()
    df["date"] = df.index.date
    summary = df.groupby("date").agg(
        bars=("Close", "count"),
        ret_mean=("LogReturn", "mean"),
        ret_std=("LogReturn", "std"),
        vol_mean=("Volume", "mean"),
        ofi_mean=("OFI", "mean") if "OFI" in df.columns else ("Close", "count"),
    )
    return summary
