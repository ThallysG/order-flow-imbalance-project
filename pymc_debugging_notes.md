---
tags: [#project, #learning]
status: completed
date: 2026-03-16
related: [[CLAUDE.md]]
---

# PyMC Debugging Notes — Notebook 03 Regime Detection

A full record of every error encountered when integrating PyMC and arviz into the
Bayesian HMM pipeline, what caused each one, and why we ultimately disabled PyMC.
Intended as a reference for the write-up and for understanding the architectural
trade-offs in Bayesian mixture modelling.

---

## Error 1 — `ImportError: cannot import name 'gaussian' from 'scipy.signal'`

### What happened
`import arviz as az` failed at kernel startup.

### Root cause
`scipy.signal.gaussian` was deprecated in SciPy 1.8 (moved to
`scipy.signal.windows.gaussian`) and removed in SciPy 1.12. The arviz version
installed in the venv predated this removal. Additionally, the venv itself was
broken: it had been created from a different path (without `career/` in the
directory tree and with spaces in the folder name), so its Python shebang was
pointing to a non-existent interpreter.

### Fix
Deleted the broken `.venv` and recreated it using Python 3.11 from Homebrew
(`/opt/homebrew/bin/python3.11`), which installed `arviz>=0.17` — a version
compatible with `scipy>=1.12`. Also registered a named Jupyter kernel pointing
to the new venv:
```bash
.venv/bin/python -m ipykernel install --user --name ofi-venv --display-name "OFI Project (.venv)"
```

### Lesson
When moving a project directory, always recreate the venv from scratch. Virtual
environments embed absolute paths and are not relocatable.

---

## Error 2 — Jupyter kernel crash (silent) during `pm.sample`

### What happened
`pm.sample` started 4 chains, all showed 0 draws, then the kernel died with an
empty exception: `PyMC failed: `.

### Root cause — Part A: wrong component shape
In `fit_hmm_pymc`, the mixture components were defined as:
```python
pm.MvNormal.dist(mu=mus[k], chol=choleskys[k], shape=(T, D))
```
Passing `shape=(T, D)` creates a PyTensor computation graph with tensors of size
`n_states × T × D`. For T = thousands of 5-minute bars, this exhausts RAM and
kills the kernel at the C level before Python can catch it.

The correct approach: let `pm.Mixture` handle broadcasting over T observations
itself. The component distribution should describe a *single observation*:
```python
pm.MvNormal.dist(mu=mus[k], chol=choleskys[k])  # shape (D,) implied
```

### Root cause — Part B: macOS multiprocessing
PyMC spawns worker processes for parallel chains using Python's `multiprocessing`
module. On macOS the default start method is `spawn` (not `fork`), which requires
pickling the entire PyTensor computation graph and sending it to each worker. When
pickling fails silently, all worker processes die at draw 0 and the empty exception
is all that surfaces.

Fix: pass `cores=1` to force sequential (in-process) sampling. Chains still run;
they just run one after another rather than in parallel. The trade-off is ~4× slower
wall time.

### Fix
```python
# regime_model.py
components = [
    pm.MvNormal.dist(mu=mus[k], chol=choleskys[k])   # no shape=(T, D)
    for k in range(n_states)
]
...
idata = pm.sample(..., cores=1)
```

---

## Error 3 — `KeyError: 'mu' are not present` in arviz

### What happened
```python
az.plot_trace(idata, var_names=['mu'], ...)
# KeyError: "['mu'] are not present"
```

### Root cause
The model builds emission means with a Python loop, giving each state its own
named variable: `mu_0`, `mu_1`. There is no variable named `mu`. The original
notebook assumed a vectorised construction (e.g.,
`pm.MvNormal("mu", ..., shape=(n_states, D))`), which was never implemented.

### Fix
Use list comprehensions to reference the per-state names:
```python
az.plot_trace(idata, var_names=[f'mu_{k}' for k in range(N_STATES)], ...)
az.plot_posterior(idata, var_names=[f'mu_{k}' for k in range(N_STATES)] + ['weights'], ...)
```

---

## Error 4 — `ValueError: 'full' covars must have shape (n_components, n_dim, n_dim)`

### What happened
`viterbi_decode` crashed when assigning `decoder.covars_ = summary["sigma"]`.
hmmlearn rejected the covariance array shape.

### Root cause
`pm.LKJCholeskyCov` stores the Cholesky factor as a **packed 1D vector** of the
lower-triangular entries (length `D*(D+1)/2`), not a full `(D, D)` matrix. For
D=2 features, that is 3 numbers: `[L[0,0], L[1,0], L[1,1]]`.

The original code did:
```python
chol_samples = posterior[f"chol_{k}"].mean(dim=("chain", "draw")).values  # shape (3,)
sigma_mean.append(chol_samples @ chol_samples.T)  # shape (3, 3) — WRONG
```
`(3,) @ (3,)` outer product gives a (3, 3) matrix, not the (2, 2) covariance
hmmlearn expects.

### Fix
Unpack the triangular vector into a lower-triangular matrix before computing `L @ L.T`:
```python
chol_packed = posterior[f"chol_{k}"].mean(dim=("chain", "draw")).values  # (3,)
L = np.zeros((D, D))
L[np.tril_indices(D)] = chol_packed  # (2, 2) lower triangular
sigma_mean.append(L @ L.T)           # (2, 2) covariance
```

---

## Error 5 — `SamplingError: Initial evaluation of model at starting point failed` (order = -inf)

### What happened
After adding an ordering constraint (`pm.Potential`) to fix label switching, PyMC
refused to initialise:
```
'order': np.float32(-inf)
```

### Root cause — Part A: label switching and why the constraint is needed
A K-state mixture model has K! identical modes: swapping the labels of any two
states leaves the likelihood unchanged. With K=2, there are 2 symmetric modes.
NUTS is a gradient-based sampler — it cannot cross the zero-probability barrier
between modes. Each chain lands in a different mode and never communicates with
the others. The result is R-hat ~1.8 and ESS ~5 despite thousands of draws.

The standard fix is to add an identifiability constraint that collapses K! modes
into 1. We chose to order states by their RealizedVol_norm emission mean:
```python
pm.Potential("order", pt.switch(mus[0][1] < mus[1][1], 0.0, -np.inf))
```
This says: if state 0 has lower volatility than state 1, the log-probability
contribution is 0 (feasible); otherwise it is -∞ (impossible).

### Root cause — Part B: jitter initialisation violates the constraint
PyMC's default `jitter+adapt_diag` initialiser adds random noise to the starting
point. With 50% probability the jitter places `mu_0[1] > mu_1[1]`, landing
directly in the forbidden region. PyMC evaluates the log-probability at the
starting point and refuses to proceed when it sees `-inf`.

### Fix
1. Sort the hmmlearn warm-start means by RealizedVol_norm (index 1) so state 0 is
   always the low-vol state.
2. Pass those sorted means as `initvals` to `pm.sample` so every chain starts in
   the feasible region:
```python
order = np.argsort(init_hmm.means_[:, 1])
init_means = init_hmm.means_[order]
...
initvals = {f"mu_{k}": init_means[k] for k in range(n_states)}
idata = pm.sample(..., initvals=initvals)
```

---

## Final Outcome — PyMC Disabled

Even after all fixes above (correct component shape, `cores=1`, packed-Cholesky
unpacking, ordering constraint, sorted `initvals`), the sampler remained
non-convergent:

| Parameter | R-hat | ESS |
|-----------|-------|-----|
| `mu_0` | 2.63 | 5 |
| `mu_1` | 2.84 | 5 |
| `weights` | 2.84 | 5 |
| `chol_0` | 2.84 | 5 |
| `chol_1` | 2.80 | 5 |

### Why NUTS fundamentally cannot solve this problem

The ordering constraint on `mu[:,1]` collapses label-switching symmetry in one
dimension, but the joint posterior over `(mu, chol, weights)` is still
geometrically pathological for NUTS:

1. **Mixture posteriors are multimodal in covariance space.** Even with ordered
   means, the LKJ Cholesky parameters can take configurations corresponding to
   different effective clusterings of the data. NUTS cannot cross the ridges
   between these configurations.

2. **The mixture likelihood is not log-concave.** NUTS assumes (implicitly) that
   the posterior is roughly unimodal and well-conditioned. The log-likelihood of
   a Gaussian mixture has saddle points and ridges that cause the leapfrog
   integrator to diverge or get trapped.

3. **ESS=5 out of 8000 draws means the sampler never left its starting region.**
   Adding more draws or tuning steps cannot fix a sampler that is geometrically
   trapped. This is not a tuning problem — it is a model-sampler mismatch.

### What would actually work (for future reference)

| Approach | Why it works | Complexity |
|----------|-------------|------------|
| **hmmlearn EM** (what we use) | Optimises Q-function directly; no sampling required | Low |
| **Collapsed Gibbs sampler** | Integrates out continuous params analytically, samples discrete assignments | High |
| **Variational inference** (`pm.fit` with ADVI) | Optimises an ELBO; handles mixture geometry better than NUTS | Medium |
| **Stan with `ordered` constraint** | Stan's HMC handles constrained geometry better than PyMC's NUTS | Medium |

### Decision

Regime detection uses **hmmlearn EM + Viterbi decoding** throughout the project.
This is documented in `CLAUDE.md` under "Limitations to Keep in Mind." The PyMC
code is preserved in `src/regime_model.py` (disabled via `USE_PYMC = False` in
the notebook) for reference.

The Bayesian uncertainty quantification on emission parameters — the original
motivation for PyMC — is treated as a known limitation of this project, consistent
with the project's stated scope constraints.
