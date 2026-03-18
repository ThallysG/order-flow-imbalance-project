---
tags: [project, learning, career]
status: active
date: 2026-03-14
last_reviewed: 2026-03-14
---

# Project Kickoff — Order Flow Imbalance (Signed-Volume / Trading-Pressure Proxies)

> **Note on naming:** This project uses OHLCV data — true Order Flow Imbalance requires order-book data. The correct framing is *signed-volume / trading-pressure proxies under regimes*. The write-up must explicitly address this data limitation.

## Goal & Success Criteria
**Goal:** Build a rigorous, TS-methodology-aligned study of trading-pressure proxies derived from OHLCV data, examining their predictive power across market regimes.

**Success looks like:**
- [ ] Hypothesis stated as falsifiable claim with clear null hypothesis
- [ ] Walk-forward validation (no look-ahead bias)
- [ ] Slippage and signal-to-execution delay modeled explicitly
- [ ] Monte Carlo simulation included
- [ ] Multiple modeling approaches compared on the same data
- [ ] Variance of model tracked as features are added
- [ ] Writeup acknowledges OHLCV limitation vs. true OFI

---

## Hypothesis
**Hypothesis:** Signed-volume proxies derived from OHLCV data (e.g., price-weighted buy/sell imbalance) have statistically significant predictive power for short-horizon returns in at least one identifiable market regime.

**What would falsify it:** Null hypothesis — proxy has no predictive power (coefficients not significant at α = 0.05 after multiple-testing correction) in any tested regime.

**How to validate:** OLS regression with walk-forward validation; t-statistics on coefficients; Sharpe ratio comparison across regimes; variance inflation factor check.

---

## Key Resources & Dependencies
| Resource | Type | Link / Location |
|----------|------|-----------------|
| Concept Map (52 concepts) | Learning | [[Order_Flow_Imbalance_Project_2026-03-13]] |
| Terms requiring further understanding | Reference | [[Terms that require further understanding - ofi]] |
| Code / notebooks | Project | `career/quant_ds_career/projects/Order_Flow_Imbalance_Project/` |
| TS methodology reference | Research | [[TS_candidate_analysis]] |
| Statistical Rethinking | Book | `Learning/stats/references/` |
| Research papers | Reference | [[research_papers]] |

---

## Milestones
| Milestone | Target Date | Status |
|-----------|-------------|--------|
| Concept map complete (52 concepts) | 2026-03-13 | `completed` |
| Baseline OLS model + walk-forward | — | `active` |
| Regime identification (HMM or rule-based) | — | `draft` |
| Slippage + execution delay modeling | — | `draft` |
| Monte Carlo simulation | — | `draft` |
| Alternative models comparison | — | `draft` |
| Final write-up (with OHLCV caveat) | — | `draft` |
| TS-style presentation / Medium article | — | `draft` |

---

## Definition of Done
- [ ] Reproducible notebooks committed to GitHub
- [ ] README explains hypothesis, data limitations, and methodology
- [ ] Results section answers: "What did we find, and how confident are we?"
- [ ] Passes self-quiz: can answer 10 interviewer questions per notebook
- [ ] Reviewed against Statistical Rethinking principles

---

## Open Questions
- What regime-identification method is most defensible with OHLCV-only data?
- How do we estimate slippage without tick data?
- What's the right multiple-testing correction for this regime × signal grid?
