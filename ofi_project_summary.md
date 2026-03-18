---
tags: [#project, #learning, #career]
status: completed
date: 2026-03-17
related: [[OFI_project_kickoff]]
---

# Order Flow Imbalance — Project Summary

## What This Project Was

This was a learning project designed to understand the **full methodological pipeline of high-frequency microstructure research** — from raw price data to rigorous out-of-sample validation — using freely available tools and publicly accessible data.

The project was not designed to produce a tradeable signal. It was designed to answer a harder question: *can I correctly implement, test, and interpret the kind of research that professional quantitative firms do, using the academic literature as a guide?*

The answer is yes. The hypothesis was not confirmed — and that outcome was anticipated, understood, and is itself part of what was learned.

---

## The Research Question

> Does order flow imbalance (OFI) predict short-term returns in SPY, and does this predictive power vary across latent volatility regimes identified by a Hidden Markov Model?

The underlying economic theory (Kyle, 1985; Cont et al., 2014) is that **informed traders leave detectable footprints** in order flow. When a participant with genuine information advantage buys aggressively, buy orders dominate the flow. Market makers, unable to distinguish informed from uninformed flow, protect themselves by revising quotes upward. That adjustment is the predicted return.

The regime hypothesis adds a second layer: information asymmetry is highest during turbulent market conditions — when news breaks, macro events unfold, or volatility spikes. If so, the same level of buy/sell imbalance should carry a stronger predictive signal during high-volatility periods than calm ones.

Both claims are well-supported in the academic literature. Both require data and resolution that exceed what this project used. The project was correctly scoped to test them at the accessible data tier, learn from the result, and understand precisely why the gap exists.

---

## What the Project Did — Stage by Stage

### Stage 1 — Data Collection
Downloaded SPY OHLCV bars at 1-minute and 5-minute resolution via `yfinance`. Cached to Parquet. Filtered to regular session (09:30–16:00 ET). Confirmed fat-tailed return distribution (Jarque-Bera) and U-shaped intraday volume profile.

**What was learned:** The hard constraints of free data — 7-day lookback on 1m bars, 60-day on 5m bars, no Level-2 order book. Understanding *why* these limits exist and what they mean for downstream analysis.

### Stage 2 — Feature Engineering
Constructed three features from raw OHLCV:
- **OFI proxy** (tick rule): `sign(ΔClose) × Volume` — approximates net buying pressure per bar
- **Realized volatility**: rolling 20-bar log-return standard deviation — captures current market turbulence
- **Forward return**: 1-bar-ahead log return — the prediction target

Within-session z-scoring applied to remove the intraday U-shape artifact from volume.

**What was learned:** The tick rule approximation, why it misclassifies ~30–40% of trades (Odders-White, 2000), what attenuation bias means in practice, and how to construct features that are economically motivated rather than ad hoc.

### Stage 3 — Regime Detection
Fit a 2-state Gaussian HMM on `[OFI_norm, RealizedVol_norm]` using Expectation-Maximization (hmmlearn). Decoded the most probable state sequence via Viterbi algorithm.

Also attempted a full Bayesian HMM via PyMC NUTS, which produced R-hat ~2.8 and ESS ~5 across all parameters — non-convergent. Root cause: mixture likelihoods create multimodal joint posteriors that gradient-based samplers cannot navigate. This failure was diagnosed, documented, and correctly attributed to an architectural incompatibility rather than a tuning problem.

**What was learned:** The mechanics of HMM EM and Viterbi decoding. Why temporal structure requires HMM over K-means. The geometry of mixture posteriors and why NUTS fails on discrete latent variables. How to read MCMC diagnostics (R-hat, ESS, trace plots) and what non-convergence actually looks like.

**What worked:** The HMM converged cleanly and found interpretable structure.
- High-Vol regime: 1,887 bars (42%), elevated volatility and absolute OFI
- Low-Vol regime: 2,590 bars (58%), suppressed volatility
- Transition matrix diagonal: 0.962 / 0.972 — average regime duration ~2–3 hours
- Clear separation in feature space; 2-state preferred over 3-state by BIC

### Stage 4 — Predictive Analysis
Fit OLS regressions with Newey-West HAC standard errors (maxlags=5). Three models: pooled baseline, regime-conditioned per regime, and an interacted model for the formal heterogeneity test.

**What was learned:** Why financial regressions require HAC-robust standard errors (serial autocorrelation and heteroskedasticity violate OLS assumptions). How to read and interpret regression output in a financial context. How to construct and interpret an F-test for structural heterogeneity. Why in-sample R² is the wrong metric for evaluating microstructure models.

**Results:**

| Model | β_OFI | p-value | R² |
|---|---|---|---|
| Pooled | −0.0000050 | 0.94 | 0.064% |
| High-Vol regime | +0.0000251 | 0.79 | 0.086% |
| Low-Vol regime | −0.0000735 | 0.056 | 0.446% |
| F-test (β₀ = β₁) | — | 0.39 | — |

No predictor reached statistical significance. The F-test failed to reject H₀. Notably, β_OFI has opposite signs across regimes — inconsistent with theory, almost certainly reflecting noise in the tick-rule proxy rather than a genuine effect.

### Stage 5 — Validation
Walk-forward out-of-sample evaluation across 5 expanding splits (60% train / 40% test). Diebold-Mariano test to formally compare regime-aware vs. pooled forecast accuracy.

**What was learned:** The difference between in-sample fit and genuine predictability. How to implement no-look-ahead walk-forward validation correctly. The Campbell-Thompson OOS R² metric and what negative OOS R² means. How the Diebold-Mariano test works and what its null hypothesis actually is.

**Results:**

| Metric | Value |
|---|---|
| OOS R² — regime-aware | −0.64% ± 0.88% |
| OOS R² — pooled | −0.38% ± 0.55% |
| OOS R² — High-Vol | −1.50% ± 1.45% |
| OOS R² — Low-Vol | −0.39% ± 1.75% |
| Mean DM statistic | −0.165 ± 1.27 |
| Mean DM p-value | 0.41 ± 0.29 |

Both models underperformed the naive mean benchmark. The regime-aware model was marginally worse than pooled. No statistically meaningful difference between models.

---

## Why the Null Result Was Expected

The project was constrained in three compounding ways that made a positive result unlikely even if the underlying effect is real:

**1. Wrong time resolution.** The OFI price-impact mechanism plays out in seconds, not minutes. Cont et al. (2014) — the primary reference — uses 10-second bars. By aggregating to 5-minute bars, any signal has already been arbitraged away by HFT participants operating at microsecond latency. The informed traders' footprints are visible for seconds; we were sampling every 300 seconds.

**2. Wrong data tier.** The tick rule misclassifies trade direction ~30–40% of the time. Real OFI requires the Level-2 order book: every limit order addition, cancellation, and execution, with true aggressor-side identification. The noise introduced by the proxy creates attenuation bias — the true β_OFI is larger than what we estimated, but we have no way to know by how much.

**3. Hardest possible instrument.** SPY is the most liquid, most analyzed, most efficiently priced instrument in the world. Every major quantitative firm monitors its order flow in real time. Any OFI signal at 5-minute bars in SPY was priced away years ago. The effect would be more detectable in individual equities — particularly mid-cap stocks where information asymmetry is higher and HFT competition is lower.

None of these are failures of methodology. They are the natural ceiling of research conducted at the free-data tier. The methodology was correctly specified; the inputs were not.

---

## What Would Make This a Real Research Project

A production version of this same hypothesis would require:

**Data:** Tick-level LOB data from a professional feed — Polygon.io, LOBSTER (academic), or IBKR's market depth API. True aggressor-side identification from exchange messages. Multi-year history (3–5 years minimum) to give walk-forward splits real statistical power. The Cont et al. (2014) definition of OFI: `(ΔnB_t × 1_{ΔaB_t ≥ 0}) − (ΔnA_t × 1_{ΔaA_t ≤ 0})` where nB and nA are best-bid and best-ask queue sizes.

**Resolution:** 10-second or 30-second bars. Possibly tick-by-tick for the regime detection input.

**Instrument selection:** Individual equities with moderate liquidity — mid-cap S&P 500 components where information asymmetry is meaningful and HFT saturation is lower.

**Model improvements:** Propagate regime uncertainty through the regression (particle filter or collapsed Gibbs sampler rather than Viterbi point estimates). Explicit measurement error model for the OFI proxy if tick-rule is still used. Bayesian hierarchical regression with partial pooling across regimes rather than separate OLS fits.

**Execution consideration:** Even with all of the above, any trading application would require sub-second execution, direct market access, and a transaction cost model. The research finding and the trading application are separate engineering problems.

---

## What This Project Demonstrates

For a portfolio or interview context, the value of this project is not the result — it is the process.

- A falsifiable hypothesis stated before any data was examined
- Correct implementation of HMM regime detection with honest documentation of the PyMC failure
- HAC-robust inference applied throughout, not vanilla OLS
- No-look-ahead walk-forward validation with a formal forecast comparison test
- A null result reported completely, with every key statistic, rather than selectively
- Clear understanding of *why* the result was null and *what data tier* would be needed to test it properly

That last point is the most important one. Understanding the gap between a clean null and a genuine negative — between "our tools weren't sharp enough" and "the effect doesn't exist" — is exactly the kind of epistemic precision that separates rigorous quantitative research from data mining.

---

## Key References

- Kyle, A.S. (1985). *Continuous auctions and insider trading.* Econometrica, 53(6), 1315–1335.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). *The price impact of order book events.* Journal of Financial Econometrics, 12(1), 47–88.
- Easley, D., Lopez de Prado, M., & O'Hara, M. (2012). *Flow toxicity and liquidity in a high-frequency world.* Review of Financial Studies, 25(5), 1457–1493.
- Hamilton, J.D. (1989). *A new approach to the economic analysis of nonstationary time series and the business cycle.* Econometrica, 57(2), 357–384.
- Odders-White, E.R. (2000). *On the occurrence and consequences of inaccurate trade classification.* Journal of Financial Markets, 3(3), 259–286.
- Diebold, F.X., & Mariano, R.S. (1995). *Comparing predictive accuracy.* Journal of Business & Economic Statistics, 13(3), 253–263.
