"""
harness.py — the ORACLE. A judge of done the agent cannot bribe.

The agent (stage 2) grades itself on its own significance and gets stuck. The
harness is a SEPARATE organ that scores a candidate against physics truth that
lives in truth.json -- a file the agent's measurement code never opens. Same
pattern as evals/coding/oracles in the higgs repo: deterministic, no LLM, the
author never judges its own output.

judge(candidate) -> OracleResult(passed, score, detail)
  score = |mass - M_H_TRUE| ; PASS if within TOL GeV.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

TRUTH_FILE = "truth.json"
TOL = 1.0  # GeV -- accept the mass within 1 GeV of truth


@dataclass
class OracleResult:
    passed: bool
    score: float
    detail: str


def _truth():
    # ONLY the harness reads truth.json. The fit code never imports this.
    return json.load(open(TRUTH_FILE))["M_H_TRUE"]


def judge(candidate: dict) -> OracleResult:
    true = _truth()
    mass = candidate["mass"]
    off = abs(mass - true)
    passed = off <= TOL
    return OracleResult(passed, round(off, 3),
                        f"mass={mass} truth={true} off={off:.2f}GeV "
                        f"{'PASS' if passed else 'FAIL'} (tol={TOL})")
