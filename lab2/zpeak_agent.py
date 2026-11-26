"""
zpeak_agent.py — the agent loop, made visible.

TASK: measure a resonance mass (Z' -> e+e-) from noisy events.
TRUTH lives ONLY inside judge(). The agent never sees it.

ONE RUN = ONE PASS THROUGH THE LOOP:

    OBSERVE   histogram of the data, current cuts, current estimate
    PLAN      pick exactly ONE move from a menu of five
    ACT       apply the move, recompute the estimate
    IMPROVE   the spine (judge) grades the ACT; outcome is appended to
              memory. The NEXT run's plan reads that memory.

The improvement is not in this file's loop — it is in what accumulates
between runs (memory.json) and, for the hyperparameter part, in what
autoresearch() leaves behind (best_config.json).

    python3 zpeak_agent.py            # one observe-plan-act-improve pass
    python3 zpeak_agent.py --auto 12  # autoresearch: tune 3 knobs, no oracle
    python3 zpeak_agent.py --reset    # wipe memory, start blind

Deterministic: seed derived from memory, so the same history replays
the same detector day.
"""
import json
import math
import os
import random
import sys

MEMORY_FILE = "memory.json"
BEST_FILE = "best_config.json"

# ── truth: ONLY judge() may see these ─────────────────────────────────────
M_TRUE = 75.0   # GeV
G_TRUE = 3.0    # GeV natural width
RES = 4.0       # detector resolution (Gaussian sigma)
N_SIG, N_BG = 120, 300
TOL = 0.05      # pass = within 5% of truth

# the agent's whole genome: three knobs, nothing else
DEFAULT_CFG = {"lo": 55.0, "hi": 100.0, "sideband": 8.0}


# ── the detector day ──────────────────────────────────────────────────────

def seed_from(cfg, mem):
    import hashlib
    raw = json.dumps([cfg, mem["runs"]], sort_keys=True)
    return int(hashlib.sha256(raw.encode()).hexdigest(), 16) % (2**32)


def make_events(rng):
    bg = [rng.uniform(50.0, 110.0) for _ in range(N_BG)]
    sig = [rng.gauss(M_TRUE, math.sqrt(RES**2 + (G_TRUE / 2)**2))
           for _ in range(N_SIG)]
    return bg + sig


# ── the estimator: fixed algorithm, config-dependent ─────────────────────

def estimate(events, cfg):
    """Sideband-subtracted mean inside [lo, hi]: the events in the
    window are signal + background; the sidebands estimate the
    background level; the excess is signal, and its (bg-subtracted)
    mean is the mass. Returns (mass, significance).
    This function is NOT editable by the agent — actuator, not brain."""
    lo, hi, sbw = cfg["lo"], cfg["hi"], cfg["sideband"]
    lo, hi = max(lo, 50.0), min(hi, 110.0)
    sbw = max(1.0, min(sbw, (hi - lo) / 2))
    win = [e for e in events if lo <= e <= hi]
    sb = [e for e in events
          if (lo - sbw <= e < lo) or (hi < e <= hi + sbw)]
    if not win or not sb:
        return float("nan"), 0.0
    f = (hi - lo) / (2 * sbw)              # window / sideband width ratio
    b_est = f * len(sb)                    # bg events expected inside window
    excess = len(win) - b_est
    if excess <= 0:
        return float("nan"), 0.0
    mean_win = sum(win) / len(win)
    mean_sb = sum(sb) / len(sb)
    # bg-subtracted mean: excess*mu_S = N*mu_win - B*mu_bg
    mass = (len(win) * mean_win - b_est * mean_sb) / excess
    signif = excess / math.sqrt(len(win))
    return mass, signif


# ── the spine: deterministic, outside the loop, uneditable ────────────────

def judge(mass):
    if mass != mass:  # nan
        return False, "NaN estimate — window/starved of sideband"
    rel = abs(mass - M_TRUE) / M_TRUE
    return rel <= TOL, f"|A-truth|/truth = {rel*100:.2f}% (tol {TOL*100:.0f}%)"


# ── OBSERVE ───────────────────────────────────────────────────────────────

def observe(events, cfg, mem):
    hist = {}
    for e in events:
        b = int(e // 5) * 5
        hist[b] = hist.get(b, 0) + 1
    print(f"\nOBSERVE  {len(events)} events, config {cfg}, "
          f"run #{mem['runs'] + 1}")
    for b in sorted(hist):
        print(f"  {b:>3.0f}-{b+5:<3.0f} {'#' * (hist[b] // 3)} {hist[b]}")


# ── PLAN: a menu, not a free-for-all ──────────────────────────────────────
# The agent (a human, an LLM, or the stub below) picks ONE move per run.
# Each move has an expected effect and a failure mode — that is the plan.

MENU = {
    "1": ("narrow window toward peak", "less background, less signal",
          lambda c: {**c, "lo": c["lo"] + 4, "hi": c["hi"] - 4}),
    "2": ("widen window", "more signal, more background",
          lambda c: {**c, "lo": c["lo"] - 4, "hi": c["hi"] + 4}),
    "3": ("shorter sidebands", "bg estimate follows local shape",
          lambda c: {**c, "sideband": c["sideband"] * 0.75}),
    "4": ("longer sidebands", "bg estimate smoother, less local",
          lambda c: {**c, "sideband": c["sideband"] * 1.3}),
    "5": ("reseed only (redraw the detector day)", "statistical fluctuation",
          lambda c: dict(c)),
}


def plan(mem, last):
    """The brain. Stub = greedy hill-climb on significance with a
    no-repeat rule. Replace this function with an LLM call and the
    rest of the file does not change — that is the point."""
    if not mem["history"]:
        return "1", "blind start: narrow toward the visible excess"
    tried = mem["history"][-1]
    if last and last["signif"] > tried.get("signif_before", 0):
        return tried["move"], f"last {tried['move']} helped, keep going"
    order = [k for k in MENU if k != tried["move"]]
    return order[0], f"last {tried['move']} stalled; try {order[0]}"


# ── IMPROVE: memory + the outcome the NEXT plan reads ─────────────────────

def improve(mem, cfg, move, why, mass, signif, ok, verdict):
    mem["runs"] += 1
    mem["history"].append({
        "run": mem["runs"], "move": move, "why": why, "cfg": cfg,
        "signif_before": mem["history"][-1]["signif"] if mem["history"] else 0,
        "mass": round(mass, 2) if mass == mass else None,
        "signif": round(signif, 2), "ok": ok, "verdict": verdict,
    })
    with open(MEMORY_FILE, "w") as f:
        json.dump(mem, f, indent=2)


# ── autoresearch: multivariable tuning WITHOUT the oracle ─────────────────

def autoresearch(n_trials, mem):
    """Trust-region random search on THREE knobs.
    Objective = significance averaged over 3 independent detector days
    (pooled) — never judge(). Overfitting to a single day is the trap:
    a config that maximizes S/sqrt(B) on one toy can be garbage on
    another. The oracle only grades the final answer, once."""
    rng = random.Random(7)
    days = [make_events(random.Random(1000 + k)) for k in range(3)]

    def score(c):
        """Honest objective: significance of the EXCESS over the
        sideband-predicted background, B = b_est (not N). Maximizing
        raw S/sqrt(N) is degenerate — it rewards wide windows that
        swallow background; S/sqrt(B) has a real interior optimum."""
        vals = []
        for ev in days:
            lo, hi, sbw = c["lo"], c["hi"], c["sideband"]
            lo, hi = max(lo, 50.0), min(hi, 110.0)
            sbw = max(1.0, min(sbw, (hi - lo) / 2))
            win = [e for e in ev if lo <= e <= hi]
            sb = [e for e in ev
                  if (lo - sbw <= e < lo) or (hi < e <= hi + sbw)]
            if not win or not sb:
                continue
            b_est = (hi - lo) / (2 * sbw) * len(sb)   # bg expected in window
            excess = len(win) - b_est
            if excess > 0:
                vals.append(excess / math.sqrt(b_est))
        return sum(vals) / len(days) if vals else 0.0

    cfg = dict(DEFAULT_CFG)
    best = (score(cfg), dict(cfg))
    radius = {"lo": 10.0, "hi": 10.0, "sideband": 4.0}
    print(f"AUTORESEARCH {n_trials} trials, objective = mean S/sqrt(B) "
          f"over {len(days)} pooled detector days, no truth")
    print("  (the search maximizes signal significance ONLY — it never "
          "sees the mass)")
    for t in range(1, n_trials + 1):
        trial = {k: cfg[k] + rng.uniform(-radius[k], radius[k])
                 for k in ("lo", "hi", "sideband")}
        s = score(trial)
        if s > best[0]:
            best = (s, dict(trial))
            cfg = dict(trial)
            print(f"  trial {t:>2}: S/sqrt(B)={s:5.2f}  "
                  f"{ {k: round(v,1) for k,v in trial.items()} }  *")
        else:
            for k in radius:
                radius[k] *= 0.97
    # grade on FRESH days the search never saw: this is the honest test
    grade_days = [make_events(random.Random(5000 + k)) for k in range(3)]
    masses = [estimate(ev, best[1])[0] for ev in grade_days]
    mass = sum(masses) / len(masses)
    ok, verdict = judge(mass)
    with open(BEST_FILE, "w") as f:
        json.dump({"cfg": best[1], "signif": s, "mass": mass}, f, indent=2)
    mem["history"].append({"run": mem["runs"], "move": "auto",
                           "cfg": best[1], "mass": round(mass, 2),
                           "signif": round(s, 2), "ok": ok,
                           "verdict": "autoresearch final grade"})
    mem["runs"] += 1
    with open(MEMORY_FILE, "w") as f:
        json.dump(mem, f, indent=2)
    print(f"  best config {best[1]}  S/sqrt(B)={best[0]:.2f}")
    print(f"  mass at best = {mass:.2f} GeV   judge: {verdict}  "
          f"{'PASS' if ok else 'FAIL'}")


def main():
    if os.path.exists(MEMORY_FILE) and "--reset" in sys.argv:
        os.remove(MEMORY_FILE)
        print("memory wiped.")
        return
    mem = (json.load(open(MEMORY_FILE)) if os.path.exists(MEMORY_FILE)
           else {"runs": 0, "history": []})
    if "--auto" in sys.argv:
        n = int(sys.argv[sys.argv.index("--auto") + 1])
        autoresearch(n, mem)
        return

    cfg = dict(DEFAULT_CFG)
    if mem["history"]:
        cfg = dict(mem["history"][-1]["cfg"])
    events = make_events(random.Random(seed_from(cfg, mem)))
    observe(events, cfg, mem)
    move, why = plan(mem, mem["history"][-1] if mem["history"] else None)
    name, risk, apply_move = MENU[move]
    print(f"PLAN     move {move}: {name}  ({why})  risk: {risk}")
    cfg = apply_move(cfg)
    events = make_events(random.Random(seed_from(cfg, mem)))
    mass, signif = estimate(events, cfg)
    print(f"ACT      new cfg {cfg} -> mass = {mass:.2f} GeV, "
          f"S/sqrt(B) = {signif:.2f}")
    ok, verdict = judge(mass)
    print(f"IMPROVE  judge: {verdict} -> {'PASS' if ok else 'FAIL'}; "
          f"written to {MEMORY_FILE} for the next plan")
    improve(mem, cfg, move, why, mass, signif, ok, verdict)


if __name__ == "__main__":
    main()
