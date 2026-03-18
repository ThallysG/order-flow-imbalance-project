"""
regime_model.py — Gaussian HMM regime detection via EM (hmmlearn).

Primary approach: fit_hmm_hmmlearn() trains a GaussianHMM with full covariance
via the Baum-Welch EM algorithm, then decodes the most probable state sequence
(MAP path) using the Viterbi algorithm.

The fit_hmm_pymc() function is preserved for reference but is NOT used in the
main analysis. PyMC NUTS was attempted but produced non-convergent chains
(R-hat ~2.8, ESS ~5) due to the multimodal joint posterior of mixture likelihoods.
See pymc_debugging_notes.md for full history. Do not re-enable without reading
that document.
"""

from __future__ import annotations

import warnings
from typing import Tuple

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from hmmlearn import hmm


def fit_hmm_pymc(
    features: np.ndarray,
    n_states: int = 2,
    draws: int = 2000,
    tune: int = 1000,
    random_seed: int = 42,
    target_accept: float = 0.9,
    cores: int = 1,
    chains: int = 4,
) -> Tuple[az.InferenceData, dict]:
    """Fit Bayesian Gaussian mixture emission parameters via PyMC NUTS.

    Samples the posterior over (mu_k, chol_k, weights) for a K-component
    Gaussian mixture. Temporal Markov structure is recovered in viterbi_decode.

    Parameters
    ----------
    features : np.ndarray, shape (T, D)
        Observed feature matrix (e.g., [OFI_norm, RealizedVol_norm]).
    n_states : int
        Number of latent regimes.
    draws, tune : int
        MCMC draw and tuning steps.
    random_seed : int
        Reproducibility seed.
    target_accept : float
        NUTS target acceptance rate.

    Returns
    -------
    idata : az.InferenceData
    summary : dict
        Posterior means for mu, Sigma, weights (n_states,).
    """
    T, D = features.shape

    # --- Step 1: Warm-start with hmmlearn ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        init_hmm = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=100,
            random_state=random_seed,
        )
        init_hmm.fit(features)

    # Sort states by RealizedVol_norm mean (index 1) ascending so state 0 is always
    # the low-vol state. This makes initvals consistent with the ordering constraint.
    order = np.argsort(init_hmm.means_[:, 1])
    init_means = init_hmm.means_[order]   # (n_states, D)
    init_covars = init_hmm.covars_[order]  # (n_states, D, D)

    # --- Step 2: PyMC Gaussian mixture model ---
    with pm.Model() as model:
        # Mixture weights: Dirichlet prior
        weights = pm.Dirichlet("weights", a=np.ones(n_states))

        # Per-state emission means and covariances
        mus = []
        choleskys = []
        for k in range(n_states):
            mu_k = pm.MvNormal(
                f"mu_{k}",
                mu=init_means[k],
                cov=np.eye(D) * 4.0,
                shape=(D,),
            )
            mus.append(mu_k)

            # LKJ Cholesky for covariance (one per state)
            sd_dist_k = pm.HalfNormal.dist(sigma=1.0, shape=D)
            chol_k, _, _ = pm.LKJCholeskyCov(
                f"chol_{k}",
                n=D,
                eta=2.0,
                sd_dist=sd_dist_k,
                compute_corr=True,
            )
            choleskys.append(chol_k)

        # Ordering constraint: force state 0 to have lower RealizedVol_norm (index 1)
        # than state 1. This breaks the K! label-switching symmetry so NUTS sees
        # a unimodal posterior. Without this, chains land in different modes and
        # R-hat / ESS collapse.
        pm.Potential(
            "order",
            pt.switch(mus[0][1] < mus[1][1], 0.0, -np.inf),
        )

        # Mixture likelihood — shape=(D,) defines a single observation;
        # pm.Mixture broadcasts over the T rows in observed=features automatically.
        components = [
            pm.MvNormal.dist(mu=mus[k], chol=choleskys[k])
            for k in range(n_states)
        ]
        obs = pm.Mixture("obs", w=weights, comp_dists=components, observed=features)

        # Sample — PyMC v5 always returns InferenceData; return_inferencedata removed.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # initvals: sorted hmmlearn means guarantee ordering constraint is
            # satisfied at the start of every chain (avoids -inf at init).
            initvals = {f"mu_{k}": init_means[k] for k in range(n_states)}
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                random_seed=random_seed,
                progressbar=True,
                cores=cores,
                initvals=initvals,
            )

    # Posterior means
    posterior = idata.posterior
    weights_mean = posterior["weights"].mean(dim=("chain", "draw")).values  # (n_states,)

    mu_mean = np.stack(
        [posterior[f"mu_{k}"].mean(dim=("chain", "draw")).values for k in range(n_states)],
        axis=0,
    )  # (n_states, D)

    # Reconstruct covariance from Cholesky posterior mean.
    # LKJCholeskyCov stores the packed lower-triangular entries as a 1D vector
    # of length D*(D+1)/2, so we must unpack before computing L @ L.T.
    sigma_mean = []
    for k in range(n_states):
        chol_packed = posterior[f"chol_{k}"].mean(dim=("chain", "draw")).values  # (D*(D+1)/2,)
        L = np.zeros((D, D))
        L[np.tril_indices(D)] = chol_packed
        sigma_mean.append(L @ L.T)
    sigma_mean = np.stack(sigma_mean, axis=0)  # (n_states, D, D)

    summary = {
        "mu": mu_mean,
        "sigma": sigma_mean,
        "weights": weights_mean,
        "n_states": n_states,
    }

    return idata, summary


def viterbi_decode(
    features: np.ndarray,
    summary: dict,
    transition_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Viterbi decoding using posterior mean emission parameters.

    Parameters
    ----------
    features : np.ndarray, shape (T, D)
    summary : dict
        Output of fit_hmm_pymc — must contain mu, sigma, weights, n_states.
    transition_matrix : np.ndarray or None
        (n_states, n_states). If None, uses a self-persistent uniform matrix.

    Returns
    -------
    states : np.ndarray, shape (T,)
        Most probable state sequence.
    """
    n_states = summary["n_states"]

    if transition_matrix is None:
        A = np.full((n_states, n_states), 0.2 / max(n_states - 1, 1))
        np.fill_diagonal(A, 0.8)
        A /= A.sum(axis=1, keepdims=True)
        transition_matrix = A

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decoder = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=1,
        )
        decoder.startprob_ = summary["weights"]
        decoder.transmat_ = transition_matrix
        decoder.means_ = summary["mu"]
        decoder.covars_ = summary["sigma"]
        states, _ = decoder.decode(features, algorithm="viterbi")

    return states


def fit_hmm_hmmlearn(
    features: np.ndarray,
    n_states: int = 2,
    random_seed: int = 42,
) -> Tuple[hmm.GaussianHMM, np.ndarray]:
    """Frequentist Gaussian HMM via EM (hmmlearn).

    Used as a fallback and for walk-forward loops where PyMC MCMC is too slow.

    Returns
    -------
    model : fitted GaussianHMM
    states : np.ndarray, shape (T,)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=200,
            random_state=random_seed,
            tol=1e-4,
        )
        model.fit(features)
        states = model.predict(features)
    return model, states


def regime_summary(states: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-regime statistics for characterization."""
    df = df.copy()
    df["regime"] = states

    agg_dict = {
        "count": ("LogReturn", "count"),
        "mean_vol": ("RealizedVol", "mean"),
        "mean_ret": ("LogReturn", "mean"),
    }
    if "OFI_norm" in df.columns:
        agg_dict["mean_ofi"] = ("OFI_norm", "mean")
    elif "OFI" in df.columns:
        agg_dict["mean_ofi"] = ("OFI", "mean")

    stats = df.groupby("regime").agg(**agg_dict)
    stats["freq"] = stats["count"] / stats["count"].sum()

    # Average regime duration (run-length encoding)
    s = pd.Series(states)
    runs = s.groupby((s != s.shift()).cumsum()).agg(["first", "count"])
    duration_by_state = runs.groupby("first")["count"].mean().rename("mean_duration_bars")
    stats = stats.join(duration_by_state, on="regime")

    return stats
