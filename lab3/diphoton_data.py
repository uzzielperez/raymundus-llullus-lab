"""
diphoton_data.py — the dummy physics: H -> gamma gamma, signal vs background.

A bump on a falling continuum. This is the whole "discovery" story reduced to
something you can hold in a CSV:

    background : steeply falling diphoton mass, ~ exp(-m / 20 GeV), 100-180 GeV
    signal     : a Gaussian bump at M_H, sigma ~ 2 GeV
    truth      : M_H = 125.0 GeV  -- visible ONLY to the harness judge (stage 3)

Every stage of the lab (vibe -> skill -> agent -> harness -> langgraph) reads
the SAME file. The diff between stages is the lesson, not the data.

Deterministic: seed is fixed, so the workshop is reproducible.
"""
from __future__ import annotations

import csv
import math
import os
import random

# ---- physics truth. The agent never gets to read this constant. ------------
M_H_TRUE = 125.0   # GeV  -- the boson mass we are "discovering"
SIGMA_DET = 2.0    # GeV  -- detector resolution of the bump
DATA = "diphoton.csv"
TRUTH = "truth.json"  # written once by the generator; only judge() may open it

M_LO, M_HI = 100.0, 180.0   # fit window
N_BKG, N_SIG = 8000, 600    # background / signal yields


def _sample_background(rng: random.Random) -> float:
    """Falling continuum via inverse-CDF of exp(-m/20) truncated to [M_LO,M_HI]."""
    tau = 20.0
    a, b = M_LO / tau, M_HI / tau
    u = rng.random()
    m = -tau * math.log(math.exp(-a) * (1.0 - u * (1.0 - math.exp(-(b - a)))))
    return m


def _sample_signal(rng: random.Random) -> float:
    return rng.gauss(M_H_TRUE, SIGMA_DET)


def generate(path: str = DATA, seed: int = 42) -> str:
    """Write the diphoton dataset + a truth.json the agent must not read."""
    rng = random.Random(seed)
    rows = []
    for i in range(N_BKG):
        rows.append((i, "bkg", _sample_background(rng)))
    for j in range(N_SIG):
        rows.append((N_BKG + j, "sig", _sample_signal(rng)))
    rng.shuffle(rows)

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event", "label", "m_yy"])
        for ev, lab, m in rows:
            w.writerow([ev, lab, f"{m:.4f}"])

    with open(TRUTH, "w") as fh:
        fh.write(f'{{"M_H_TRUE": {M_H_TRUE}, "sigma_det": {SIGMA_DET}}}\n')
    return path


def load(path: str = DATA):
    """Return (masses, labels). Labels are present in the file (it's a toy);
    the *mass truth* lives only in truth.json, which only judge() reads."""
    masses, labels = [], []
    with open(path) as fh:
        r = csv.DictReader(fh)
        for row in r:
            masses.append(float(row["m_yy"]))
            labels.append(row["label"])
    return masses, labels


if __name__ == "__main__":
    p = generate()
    m, l = load(p)
    nsig = sum(1 for x in l if x == "sig")
    print(f"wrote {p}: {len(m)} events ({nsig} signal), "
          f"mass range {min(m):.1f}-{max(m):.1f} GeV")
