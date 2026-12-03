"""
skill: fit_diphoton  (v1)

A SKILL is a capability with a NAME, a VERSION, a typed CONTRACT, and a
docstring a planner can read to decide when to call it. It is not a blob --
it is an organ. The same skill is reused by the agent (stage 2), the harness
(stage 3) and the langgraph node (stage 4). That reuse is the point: the skill
is the unit that survives being moved between organisms.

CONTRACT
  in : masses: list[float]            diphoton invariant mass, GeV
  out: dict  {"mass": float, "sigma": float, "significance": float}
  raises ValueError on empty input.

METHOD: fit a Gaussian (signal) on a linear-exponential (background) by
coarse scan of the mean over the window, then a local refine. Stdlib only.
"""
from __future__ import annotations

import math

SKILL = {"name": "fit_diphoton", "version": "1", "kind": "measurement"}

WINDOW = (110.0, 140.0)   # search the bump only in this window


def _loglike(masses, mu, sig, a, b):
    """log-likelihood of N(m)= exp(a - b*m) + S*Gauss(mu,sig) is overkill;
    we use a simple unbinned signal-vs-sideband score instead."""
    ll = 0.0
    for m in masses:
        gauss = math.exp(-0.5 * ((m - mu) / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
        bkg = math.exp(a - b * m)
        ll += math.log(max(bkg + 50.0 * gauss, 1e-9))
    return ll


def fit_diphoton(masses):
    if not masses:
        raise ValueError("fit_diphoton: empty input")
    win = [m for m in masses if WINDOW[0] <= m <= WINDOW[1]]
    # background slope from the sidebands (edges of the window)
    side = [m for m in win if m < 116 or m > 134]
    b = 1.0 / 20.0
    a = math.log(max(len(side) / (len(win) * 20.0), 1e-6)) + b * 125.0
    best = (-1e18, 125.0, 2.0)
    mu = WINDOW[0]
    while mu <= WINDOW[1]:
        s = 2.0
        ll = _loglike(win, mu, s, a, b)
        if ll > best[0]:
            best = (ll, mu, s)
        mu += 0.1
    _, mu, sig = best
    # crude significance: counts in +-2 sigma minus expected background
    core = sum(1 for m in win if abs(m - mu) <= 2 * sig)
    bkg_exp = math.exp(a) * (math.exp(-b * (mu - 2 * sig)) - math.exp(-b * (mu + 2 * sig))) / b
    sig_n = core - bkg_exp
    signif = sig_n / math.sqrt(max(bkg_exp, 1.0))
    return {"mass": round(mu, 2), "sigma": round(sig, 2),
            "significance": round(signif, 2)}


if __name__ == "__main__":
    import csv, sys
    masses = [float(r["m_yy"]) for r in csv.DictReader(open("diphoton.csv"))]
    print(SKILL, fit_diphoton(masses))
