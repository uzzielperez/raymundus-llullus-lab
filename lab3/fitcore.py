"""
fitcore.py — the shared measurement organ, reused by skill/agent/harness/graph.

One Gaussian (signal) on an exponential (background), unbinned, coarse-to-fine
scan of the mean. Stdlib only. The agent tunes `window`; the harness scores the
result against truth that lives OUTSIDE this file.
"""
from __future__ import annotations

import math


def _bkg_params(masses, window):
    lo, hi = window
    win = [m for m in masses if lo <= m <= hi]
    side = [m for m in win if m < lo + 6 or m > hi - 6]
    b = 1.0 / 20.0
    density = max(len(side) / (max(len(win), 1) * 12.0), 1e-6)
    a = math.log(density) + b * ((lo + hi) / 2.0)
    return a, b


def _score(masses, mu, sig, a, b, nsig=50.0):
    norm = sig * math.sqrt(2 * math.pi)
    ll = 0.0
    for m in masses:
        gauss = math.exp(-0.5 * ((m - mu) / sig) ** 2) / norm
        ll += math.log(max(math.exp(a - b * m) + nsig * gauss, 1e-9))
    return ll


def fit(masses, window=(110.0, 140.0), sigma=2.0):
    if not masses:
        raise ValueError("fit: empty input")
    lo, hi = window
    win = [m for m in masses if lo <= m <= hi]
    a, b = _bkg_params(masses, window)
    best = (-1e18, (lo + hi) / 2.0)
    mu = lo
    while mu <= hi:                      # coarse
        s = _score(win, mu, sigma, a, b)
        if s > best[0]:
            best = (s, mu)
        mu += 0.5
    mu0 = best[1]
    mu = mu0 - 0.5                       # fine
    while mu <= mu0 + 0.5:
        s = _score(win, mu, sigma, a, b)
        if s > best[0]:
            best = (s, mu)
        mu += 0.05
    mu = best[1]
    core = sum(1 for m in win if abs(m - mu) <= 2 * sigma)
    bkg_exp = (math.exp(a - b * (mu - 2 * sigma)) -
               math.exp(a - b * (mu + 2 * sigma))) / b
    signif = (core - bkg_exp) / math.sqrt(max(bkg_exp, 1.0))
    return {"mass": round(mu, 2), "sigma": round(sigma, 2),
            "significance": round(signif, 2)}
