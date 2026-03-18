# Order Flow Imbalance — Regime Study (SPY)

## The 30-Second Narrative

I built a signal study asking whether order flow imbalance predicts short-term returns in SPY, and whether that predictive power varies across latent volatility regimes. I detected regimes using a 2-state Gaussian HMM fit by EM via hmmlearn, then tested regime-conditioned OLS regressions with Newey-West HAC standard errors. I validated out-of-sample using a 5-split walk-forward scheme and tested whether the regime-aware model outperforms a pooled baseline using the Diebold-Mariano test.

---

## Research Question & Hypothesis

**Does order flow imbalance (OFI) predict short-term returns in SPY, and does this predictive power vary across latent volatility regimes?**

**Hypothesis:** OFI has statistically significant predictive power over short-term returns in SPY, and this predictive power is heterogeneous across latent volatility regimes identified by a Hidden Markov Model.

---

## Methodology

```
Data (yfinance SPY 5m, 60 days)
    → Feature Engineering (OFI proxy, realized vol, forward returns)
    → Regime Detection (2-state Gaussian HMM, hmmlearn EM + Viterbi)
    → Predictive Analysis (regime-conditioned OLS with Newey-West HAC SEs)
    → Validation (5-split walk-forward OOS, Diebold-Mariano test)
```

### Data
- **Source:** `yfinance`, SPY equity ETF
- **Bars:** 5-minute, last 60 calendar days (~4,680 bars)
- **Session filter:** 09:30–16:00 ET only (regular trading hours)
- **Limitation:** yfinance does not provide LOB/quote data; OFI is approximated via the tick rule

### OFI Proxy
Tick-rule trade-direction approximation (Easley, Lopez de Prado & O'Hara, 2012):
```
OFI_t = sign(Close_t - Close_{t-1}) × Volume_t
```
Proxies net buying pressure per bar without level-2 data. Noisy by construction — misclassification of trade direction attenuates β_OFI toward zero.

### Regime Detection — Gaussian HMM (hmmlearn EM)
- **Emissions:** 2D Multivariate Normal on `(OFI_norm, RealizedVol_norm)` per latent state
- **States:** 2 (primary); 3-state robustness check via BIC
- **Algorithm:** Baum-Welch EM, 200 iterations, `random_state=42`
- **Decoding:** Viterbi algorithm — MAP state sequence
- **States interpretable as:** Low-Vol and High-Vol regimes (separated by RealizedVol_norm mean)

### Predictive Analysis
For each regime k, we fit:
```
r_{t+1} = α_k + β_k × OFI_t + γ_k × r_t + δ_k × RealizedVol_t + ε_t
```
with Newey-West HAC standard errors (corrects for heteroskedasticity and autocorrelation in financial returns). Core test: H₀: β_0 = β_1 (OFI has the same predictive power across regimes).

### Validation
- Walk-forward OOS: 5 expanding windows, 60/40 train/test split
- Diebold-Mariano test: regime-aware model vs. pooled OLS baseline
- Metrics: OOS R² per regime, DM statistic + p-value

---

## Key Findings

*Run notebooks 01–05 in sequence, then update this table from the output of notebook 05, section 5.*

| Metric | Value |
|--------|-------|
| Regime 0 β_OFI | TBD |
| Regime 1 β_OFI | TBD |
| OOS R² (regime-aware) | TBD |
| OOS R² (pooled) | TBD |
| DM statistic (p-value) | TBD |

---

## Literature

- Easley, D., Lopez de Prado, M. M., & O'Hara, M. (2012). *Flow toxicity and liquidity in a high-frequency world.* Review of Financial Studies, 25(5), 1457–1493.
- Hamilton, J. D. (1989). *A new approach to the economic analysis of nonstationary time series and the business cycle.* Econometrica, 57(2), 357–384.
- Cont, R. (2001). *Empirical properties of asset returns: Stylized facts and statistical issues.* Quantitative Finance, 1(2), 223–236.

---

## Limitations

1. **Short history:** yfinance caps 5m bars at 60 days; walk-forward test sets are small and results have high variance.
2. **OFI proxy quality:** Without LOB data, the tick-rule is a noisy approximation. Real OFI (Cont et al., 2014) would be preferable.
3. **MAP regime labels:** Viterbi gives the single most probable state sequence; uncertainty in regime assignments is not propagated into the OLS stage.
4. **Single asset:** Results may not generalize beyond SPY without further testing.
5. **No transaction costs:** OFI predictability at 5-minute horizon may not survive bid-ask spreads and market impact.

---

## Reproduction

```bash
pip install -r requirements.txt
# Run notebooks in order:
jupyter notebook notebooks/01_data_collection.ipynb
jupyter notebook notebooks/02_feature_engineering.ipynb
jupyter notebook notebooks/03_regime_detection.ipynb
jupyter notebook notebooks/04_predictive_analysis.ipynb
jupyter notebook notebooks/05_validation.ipynb
```

All random seeds are fixed (`random_seed=42`). Notebook 01 auto-downloads and caches data to `data/raw/`. Subsequent notebooks load from cache.

---

## Disclaimer

This project is for **educational and research purposes only**. Nothing in this repository constitutes financial advice, investment advice, or a recommendation to buy or sell any security. Past predictive performance in backtests does not guarantee future results. Use at your own risk.
