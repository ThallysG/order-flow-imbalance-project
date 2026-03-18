"""
evaluation.py — Walk-forward OOS engine, Diebold-Mariano test, regression metrics.

Usage:
    from src.evaluation import walk_forward_eval, diebold_mariano
    results = walk_forward_eval(df_feat, n_splits=5)
    dm_stat, dm_pval = diebold_mariano(e1, e2)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.regime_model import fit_hmm_hmmlearn


def fit_regime_ols(
    df: pd.DataFrame,
    regime_col: str = "regime",
    y_col: str = "ForwardReturn",
    x_cols: list | None = None,
) -> dict:
    """Fit regime-conditioned OLS with Newey-West HAC standard errors.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain regime_col, y_col, and x_cols.
    regime_col : str
        Column with integer regime labels.
    y_col : str
        Dependent variable (forward return).
    x_cols : list
        Regressor columns. Defaults to ["OFI_norm", "LogReturn", "RealizedVol"].

    Returns
    -------
    dict keyed by regime integer → statsmodels RegressionResultsWrapper
    """
    if x_cols is None:
        x_cols = ["OFI_norm", "LogReturn", "RealizedVol"]

    available = [c for c in x_cols if c in df.columns]
    results = {}

    for regime in sorted(df[regime_col].unique()):
        mask = df[regime_col] == regime
        sub = df.loc[mask, [y_col] + available].dropna()

        if len(sub) < 30:
            print(f"  [eval] Regime {regime}: too few obs ({len(sub)}), skipping OLS.")
            results[regime] = None
            continue

        X = sm.add_constant(sub[available])
        y = sub[y_col]

        ols = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        results[regime] = ols

    return results


def pooled_ols(
    df: pd.DataFrame,
    y_col: str = "ForwardReturn",
    x_cols: list | None = None,
) -> object:
    """Pooled OLS baseline (ignores regime)."""
    if x_cols is None:
        x_cols = ["OFI_norm", "LogReturn", "RealizedVol"]
    available = [c for c in x_cols if c in df.columns]
    sub = df[[y_col] + available].dropna()
    X = sm.add_constant(sub[available])
    y = sub[y_col]
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


def predict_regime_ols(
    df_test: pd.DataFrame,
    regime_results: dict,
    pooled_result,
    x_cols: list | None = None,
) -> pd.DataFrame:
    """Generate predictions from regime-conditioned and pooled models.

    Returns DataFrame with columns: y_true, y_regime, y_pooled, regime.
    """
    if x_cols is None:
        x_cols = ["OFI_norm", "LogReturn", "RealizedVol"]
    available = [c for c in x_cols if c in df_test.columns]

    out = df_test[["ForwardReturn", "regime"]].copy()
    out["y_true"] = out["ForwardReturn"]
    out["y_regime"] = np.nan
    out["y_pooled"] = np.nan

    for regime, res in regime_results.items():
        if res is None:
            continue
        mask = out["regime"] == regime
        X_test = sm.add_constant(df_test.loc[mask, available], has_constant="add")
        try:
            out.loc[mask, "y_regime"] = res.predict(X_test)
        except Exception:
            pass

    X_all = sm.add_constant(df_test[available], has_constant="add")
    try:
        out["y_pooled"] = pooled_result.predict(X_all)
    except Exception:
        pass

    return out.dropna(subset=["y_true", "y_regime", "y_pooled"])


def oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Out-of-sample R² = 1 - SS_res / SS_tot (can be negative)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return np.nan
    return 1.0 - ss_res / ss_tot


def diebold_mariano(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
) -> Tuple[float, float]:
    """Diebold-Mariano test: H0 — equal predictive accuracy.

    Parameters
    ----------
    e1, e2 : np.ndarray
        Forecast errors (y_true - y_pred) for model 1 and 2.
    h : int
        Forecast horizon (for HAC lag selection).

    Returns
    -------
    dm_stat : float
    p_value : float (two-sided)
    """
    d = e1 ** 2 - e2 ** 2  # loss differential (MSE-based)
    T = len(d)
    d_bar = np.mean(d)

    # HAC variance of d_bar: Newey-West with lag = h - 1
    max_lag = max(1, h - 1)
    gamma0 = np.var(d, ddof=1)
    acov = sum(
        (1 - j / (max_lag + 1)) * np.cov(d[j:], d[:-j])[0, 1]
        for j in range(1, max_lag + 1)
    ) if max_lag > 0 else 0.0
    var_d = (gamma0 + 2 * acov) / T

    if var_d <= 0:
        return np.nan, np.nan

    dm_stat = d_bar / np.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return float(dm_stat), float(p_value)


def walk_forward_eval(
    df_feat: pd.DataFrame,
    n_splits: int = 5,
    n_states: int = 2,
    train_frac: float = 0.6,
    feature_cols: list | None = None,
    y_col: str = "ForwardReturn",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Walk-forward out-of-sample evaluation.

    For each of n_splits windows:
      1. Split into train/test (expanding window).
      2. Fit hmmlearn HMM on train features.
      3. Decode regimes for train and test.
      4. Fit regime-conditioned OLS on train.
      5. Predict on test; compute OOS R² and DM test.

    Returns
    -------
    pd.DataFrame with per-window metrics.
    """
    if feature_cols is None:
        feature_cols = ["OFI_norm", "RealizedVol_norm"]

    available = [c for c in feature_cols if c in df_feat.columns]
    df = df_feat.dropna(subset=available + [y_col]).copy()
    T = len(df)

    # Create expanding window splits
    min_train = int(T * train_frac)
    step = (T - min_train) // n_splits

    records = []
    for i in range(n_splits):
        train_end = min_train + i * step
        test_end = min(train_end + step, T)

        if test_end <= train_end:
            break

        df_train = df.iloc[:train_end].copy()
        df_test = df.iloc[train_end:test_end].copy()

        # Fit HMM on train
        feats_train = df_train[available].values
        feats_test = df_test[available].values

        try:
            model, train_states = fit_hmm_hmmlearn(feats_train, n_states=n_states, random_seed=random_seed)
            test_states = model.predict(feats_test)
        except Exception as e:
            print(f"  [walk_forward] Split {i}: HMM failed — {e}")
            continue

        df_train["regime"] = train_states
        df_test["regime"] = test_states

        # Fit OLS on train
        regime_res = fit_regime_ols(df_train, y_col=y_col)
        pooled_res = pooled_ols(df_train, y_col=y_col)

        # Predict on test
        preds = predict_regime_ols(df_test, regime_res, pooled_res)
        if len(preds) < 10:
            continue

        y_true = preds["y_true"].values
        y_regime = preds["y_regime"].values
        y_pooled = preds["y_pooled"].values

        e_regime = y_true - y_regime
        e_pooled = y_true - y_pooled

        dm_stat, dm_pval = diebold_mariano(e_pooled, e_regime)

        record = {
            "split": i,
            "train_size": train_end,
            "test_size": len(preds),
            "oos_r2_regime": oos_r2(y_true, y_regime),
            "oos_r2_pooled": oos_r2(y_true, y_pooled),
            "dm_stat": dm_stat,
            "dm_pval": dm_pval,
        }

        # Per-regime OOS R²
        for k in sorted(preds["regime"].unique()):
            mask = preds["regime"] == k
            if mask.sum() < 5:
                continue
            r2k = oos_r2(preds.loc[mask, "y_true"].values, preds.loc[mask, "y_regime"].values)
            record[f"oos_r2_regime_{k}"] = r2k

        records.append(record)
        print(f"  Split {i}: OOS R² regime={record['oos_r2_regime']:.4f}, "
              f"pooled={record['oos_r2_pooled']:.4f}, DM p={dm_pval:.3f}")

    return pd.DataFrame(records)
