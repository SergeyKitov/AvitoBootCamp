"""Fit the first-stage model with grouped conditional likelihood."""

import logging

import numpy as np
from scipy.optimize import minimize

from recsys.snapshot import Array

from .collect import LIGHT
from .demand import ROOT


def conditional_fit(x: Array, y: Array, mass: Array, lengths: Array) -> Array:
    """Minimize query-averaged log loss; condition on at least one reachable positive.

    In a row block the exact normalizer over the head and all positives is augmented
    with a stratified estimate of the tail partition sum. Only training uses sampling.
    """
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    if not np.allclose(np.add.reduceat(y, starts), 1):
        raise ValueError("Query labels must sum to 1")
    scale = np.maximum(np.std(x, axis=0, dtype=np.float64), 0.1)
    data = np.ascontiguousarray(x / scale)
    penalty = 0.001

    def objective(w: Array) -> tuple[float, Array]:
        logits = data @ w
        z = logits + mass
        m = np.maximum.reduceat(z, starts)
        exp = np.exp(z - np.repeat(m, lengths))
        norm = np.add.reduceat(exp, starts)
        loss = (np.sum(m + np.log(norm)) - y @ logits) / len(lengths)
        grad = (exp / np.repeat(norm, lengths) - y) @ data / len(lengths)
        return loss + penalty / 2 * (w @ w), grad + penalty * w

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-8},
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x / scale


def fit_light() -> Array:
    """Persist the raw coefficients. Centering cancels within each query."""
    with np.load(ROOT / "training_5.npz") as data:
        coef = conditional_fit(data["x"], data["y"], data["mass"], data["lengths"])
    logging.info("choice coefficients %s", dict(zip(LIGHT, coef.round(3).tolist())))
    np.save(ROOT / "choice.npy", coef)
    return coef
