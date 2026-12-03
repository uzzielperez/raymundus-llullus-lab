"""
demo.py -- LIVE demo: vibe -> skill -> agent -> harness -> langgraph (closed loop).

One running example: discover a 125 GeV Higgs in a diphoton mass spectrum.
Each stage prints what it does AND shows its plot INLINE (opencode/Jupyter/Colab).
The 'brain' is a stub (no API key). The final stage is a CLOSED LOOP: the graph
routes on the unbribeable oracle and iterates until the world agrees.

    python3 demo.py            # all stages
    python3 demo.py 0 1 2 3 4  # just those stages
"""
from __future__ import annotations
import math, os, random, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from show import show

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
M_H_TRUE, SIGMA = 125.0, 2.0          # hidden truth -- read ONLY by the judge
M_LO, M_HI, NB, NS = 100.0, 180.0, 8000, 120
TAU = 12.0                            # background slope (steeper -> wide fits get pulled)

# ------------------------------------------------------------------- data ----
def _bkg(rng):
    a, b = M_LO/TAU, M_HI/TAU; u = rng.random()
    return -TAU*math.log(math.exp(-a)*(1.0 - u*(1.0-math.exp(-(b-a)))))

def make_data(seed=42):
    rng = random.Random(seed)
    return [_bkg(rng) for _ in range(NB)] + [rng.gauss(M_H_TRUE, SIGMA) for _ in range(NS)]

MASS = make_data()
_EDGES = np.linspace(M_LO, M_HI, 81)
_H, _E = np.histogram(MASS, bins=_EDGES); _C = (_E[:-1]+_E[1:])/2.0; _W = _E[1]-_E[0]

def _bkg_params(masses, lo=110.0, hi=140.0):
    """Fit an exponential rate to the SIDEBANDS only (mask the signal region).
    Returns (rate a, slope b) so that  dN/dm = exp(a - b*m)  [events / GeV]."""
    win = [m for m in masses if lo <= m <= hi]
    side = [m for m in win if m < lo+6 or m > hi-6]
    b = 1.0/TAU
    side_width = 12.0                              # GeV of sideband used (6 each side)
    dens = len(side) / side_width                  # events / GeV (rate at window centre)
    a = math.log(dens) + b*((lo+hi)/2.0)
    return a, b

def _bkg_density(m, a, b):                 # events / GeV at mass m
    return math.exp(a - b*m)

def _spectrum(ax, title=""):
    ax.bar(_C, _H, width=_W*0.9, color="#c6dbef", edgecolor="white", label="data")
    ax.axvline(M_H_TRUE, c="k", ls="--", lw=1.2)
    ax.set_xlabel("m_γγ [GeV]"); ax.set_title(title); ax.legend(loc="upper right", fontsize=8)

# --------------------------------------------------------- STAGE 0: VIBE -----
def stage0():
    blob = float(_C[np.argmax(_H)])
    fig, ax = plt.subplots(figsize=(7,3.2)); _spectrum(ax, f"STAGE 0 · vibe: point at the tallest bin -> {blob:.0f} GeV")
    ax.axvline(blob, c="#e6550d", lw=2, label="the vibe")
    ax.legend(loc="upper right", fontsize=8)
    show(fig, f"{OUT}/stage0_vibe.png")
    print(f"[0 VIBE]  tallest bin = {blob:.0f} GeV  (truth 125) -- that's the BACKGROUND peak. Wrong, and it cannot tell.")
    return blob

# -------------------------------------------------------- STAGE 1: SKILL -----
def _score(ms, mu, sig, a, b, nsig=50.0):
    norm = sig*math.sqrt(2*math.pi); ll = 0.0
    for m in ms:
        g = math.exp(-0.5*((m-mu)/sig)**2)/norm
        ll += math.log(max(_bkg_density(m,a,b) + nsig*norm*0 + nsig*g, 1e-9))
    return ll

def fit(masses, window=(110.0,140.0), sigma=2.0):
    lo, hi = window; win = [m for m in masses if lo <= m <= hi]
    a, b = _bkg_params(masses, lo, hi)
    best = (-1e18, (lo+hi)/2.0); mu = lo
    while mu <= hi:
        s = _score(win, mu, sigma, a, b)
        if s > best[0]: best = (s, mu)
        mu += 0.5
    mu0 = best[1]; mu = mu0-0.5
    while mu <= mu0+0.5:
        s = _score(win, mu, sigma, a, b)
        if s > best[0]: best = (s, mu)
        mu += 0.05
    mu = best[1]
    # expected background in the +-2sigma signal window, from the sideband fit
    B = _bkg_density(mu-2*sigma,a,b)*2*sigma if abs(b) < 1e-9 else \
        (math.exp(a-b*(mu-2*sigma)) - math.exp(a-b*(mu+2*sigma)))/b
    Nwin = sum(1 for m in win if abs(m-mu) <= 2*sigma)
    S = Nwin - B
    return {"mass": round(mu,2), "sigma": sigma, "window": list(window),
            "S": round(S,1), "B": round(B,1), "N": Nwin,
            "significance": round(S/math.sqrt(max(B,1.0)),2),          # CORRECT: (N-B)/sqrt(B)
            "naive_significance": round(S/math.sqrt(max(Nwin,1.0)),2)}  # rookie: (N-B)/sqrt(N)

SKILL = {"name":"fit_diphoton","version":"1","kind":"measurement",
         "description":"Fit a Gaussian bump on an exponential background.",
         "parameters":{"type":"object","properties":{
             "masses":{"type":"array"},"window":{"type":"array"}},"required":["masses"]}}
REGISTRY = {SKILL["name"]: fit}

def planner(task):
    print(f"[1 SKILL] planner reads task: {task!r}   available: {list(REGISTRY)} -> chooses {SKILL['name']}")
    return SKILL["name"]

def stage1():
    print("[1 SKILL] contract:", json.dumps({k:SKILL[k] for k in ("name","version","kind")}))
    name = planner("find the resonance in the diphoton mass")
    res = REGISTRY[name](MASS, window=(110.0,140.0))
    a, b = _bkg_params(MASS, 110, 140)
    fig, ax = plt.subplots(figsize=(7,3.2)); _spectrum(ax, f"STAGE 1 · skill: fit bump+background -> {res['mass']:.1f} GeV")
    xs = np.linspace(110,140,200)
    ax.plot(xs, np.exp(a-b*xs)*_W*len(MASS)/30.0, c="#e6550d", lw=2, label="background (sideband fit)")
    ax.axvline(res["mass"], c="#31a354", lw=2, label=f"fit {res['mass']} GeV")
    ax.legend(loc="upper right", fontsize=8)
    show(fig, f"{OUT}/stage1_skill.png")
    print(f"[1 SKILL] fit = {res['mass']} GeV  (close -- but it cannot verify itself)")
    return res

# ------------------------------------------------- THE DISCOVERY ARC ---------
def discovery(res, title):
    """The actual process: background -> the excess appears -> significance."""
    a, b = _bkg_params(MASS, 110, 140)
    fig, ax = plt.subplots(figsize=(7,3.2))
    _spectrum(ax, title)
    xs = np.linspace(110,140,200)
    bkg = np.exp(a-b*xs)*_W*len(MASS)/30.0
    ax.plot(xs, bkg, c="#e6550d", lw=2, label="background (sideband fit)")
    ax.fill_between(xs, bkg, where=(xs>=res["mass"]-4)&(xs<=res["mass"]+4), color="#31a354", alpha=.35, label="excess")
    ax.text(res["mass"], _H.max()*0.55, f"S={res['S']:.0f}  B={res['B']:.0f}\nZ=(S-B)/√B={res['significance']:.1f}σ",
            ha="center", fontsize=9, color="#1a7a1a",
            bbox=dict(boxstyle="round", fc="white", ec="#1a7a1a"))
    ax.legend(loc="upper right", fontsize=8)
    show(fig, f"{OUT}/discovery.png")
    print(f"[DISCOVER] at {res['mass']} GeV: S-B={res['S']:.0f} over B={res['B']:.0f} -> Z={res['significance']:.1f}σ")

# -------------------------------------------------------- STAGE 2: AGENT -----
MENU = [(110,140),(115,135),(118,132),(120,130),(121,129),(122,128)]
def stage2():
    mem = {"best":None,"history":[]}
    print("[2 AGENT] loop OBSERVE->PLAN->ACT->IMPROVE, self-graded on significance (its own metric):")
    for i,window in enumerate(MENU):
        res = REGISTRY["fit_diphoton"](MASS, window=window)
        g = res["significance"]
        if not mem["best"] or g >= mem["best"]["significance"]:
            mem["best"] = {"window":list(window), **res}
        mem["history"].append({"window":list(window),"mass":res["mass"],"z":g,
                               "off":round(abs(res["mass"]-M_H_TRUE),2)})
        print(f"[2 AGENT]   run {i+1}: window={window} mass={res['mass']} self-grade Z={g}  (off truth {abs(res['mass']-M_H_TRUE):.2f})")
    best = mem["best"]
    ms=[h["mass"] for h in mem["history"]]; zs=[h["z"] for h in mem["history"]]; of=[h["off"] for h in mem["history"]]
    fig, ax = plt.subplots(1,3, figsize=(11,3.2))
    ax[0].plot(range(1,7), ms, "o-", c="#31a354"); ax[0].axhline(M_H_TRUE, c="k", ls="--")
    ax[0].set_title("mass (truth = dashed)"); ax[0].set_xlabel("run"); ax[0].set_ylabel("mass")
    ax[1].plot(range(1,7), zs, "s-", c="#e6550d"); ax[1].set_title("what the agent MAXIMISES (Z)")
    ax[1].set_xlabel("run")
    ax[2].plot(range(1,7), of, "^-", c="#6a51a3"); ax[2].set_title("what we WANT minimised (off truth)")
    ax[2].set_xlabel("run")
    show(fig, f"{OUT}/stage2_agent.png")
    print(f"[2 AGENT] self-graded BEST = {best['mass']} GeV (window {best['window']}) -- it maximised Z, but has NO ground truth: it cannot tell 124.65 from 125.0")
    return best

# ------------------------------------------------------- STAGE 3: HARNESS ----
from dataclasses import dataclass
@dataclass
class OracleResult: passed: bool; score: float; detail: str
def judge(candidate, tol=1.0):
    off = abs(candidate["mass"] - M_H_TRUE)
    return OracleResult(off <= tol, round(off,3),
        f"mass={candidate['mass']} truth={M_H_TRUE} off={off:.2f}GeV {'PASS' if off<=tol else 'FAIL'}")

def stage3(agent_best):
    v_best = judge(agent_best)
    tight = REGISTRY["fit_diphoton"](MASS, window=(122,128))
    v_tight = judge(tight)
    print(f"[3 HARNESS] the agent's self-grade is Z; the harness grades on TRUTH (off = |mass-125|):")
    print(f"[3 HARNESS]   agent's pick:  {v_best.detail}")
    print(f"[3 HARNESS]   tighter pick:  {v_tight.detail}  <- closer to truth, but the agent's Z could not see that")
    fig, ax = plt.subplots(figsize=(7,2.6))
    for i,(m,v) in enumerate([(agent_best["mass"],v_best),(tight["mass"],v_tight)]):
        c = "#2ca02c" if v.passed else "#d62728"
        ax.scatter([m],[i], s=220, c=c)
        ax.text(m, i+0.18, v.detail, ha="center", fontsize=8, color=c)
    ax.axvline(M_H_TRUE, c="k", ls="--"); ax.set_yticks([0,1]); ax.set_yticklabels(["agent pick","tighter"])
    ax.set_xlim(123.5,125.5); ax.set_ylim(-0.5,1.6)
    ax.set_title("STAGE 3 · harness reads truth.json the fit never sees -> grades on TRUTH, not Z")
    show(fig, f"{OUT}/stage3_harness.png")
    return v_best

# ----------------------------------------------------- STAGE 4: LANGGRAPH ----
def stage4():
    try:
        from langgraph.graph import StateGraph, END; HAVE = True
    except ImportError:
        HAVE = False
    trace = []
    def loop():
        for i,window in enumerate(MENU):
            res = REGISTRY["fit_diphoton"](MASS, window=window); v = judge(res)
            trace.append(f"step {i}: win={window} mass={res['mass']} {v.detail}")
            print(f"[4 GRAPH] {trace[-1]}")
            if v.passed:
                print("[4 GRAPH] ORACLE PASS -> route to END (loop stops on the world, not a vibe)")
                return res, v
        return res, v
    if HAVE:
        from typing import TypedDict
        class S(TypedDict, total=False):
            step:int; window:tuple; result:dict; verdict:object; trace:list
        def observe(s): return {"step":0,"trace":[]}
        def plan(s): return {"window":MENU[min(s["step"],len(MENU)-1)]}
        def act(s): return {"result":REGISTRY["fit_diphoton"](MASS,window=s["window"])}
        def judge_n(s): return {"verdict":judge(s["result"])}
        def route(s): return "done" if (s["verdict"].passed or s["step"]>=len(MENU)-1) else "improve"
        def improve(s): return {"step":s["step"]+1,"trace":s["trace"]+[f"step {s['step']}: win={s['window']} mass={s['result']['mass']} {s['verdict'].detail}"]}
        g = StateGraph(S)
        for n,f in [("observe",observe),("plan",plan),("act",act),("judge",judge_n),("improve",improve)]:
            g.add_node(n,f)
        g.set_entry_point("observe")
        g.add_edge("observe","plan"); g.add_edge("plan","act"); g.add_edge("act","judge")
        g.add_conditional_edges("judge", route, {"improve":"improve","done":END})
        g.add_edge("improve","plan")
        out = g.compile().invoke({}); trace[:] = out["trace"]
        res, v = out["result"], out["verdict"]
    else:
        res, v = loop()
    fig, ax = plt.subplots(figsize=(7,3.2))
    _spectrum(ax, f"STAGE 4 · CLOSED LOOP -> {res['mass']} GeV  {v.detail.split()[-1]}")
    ax.axvline(res["mass"], c="#6a51a3", lw=2, label=f"loop result {res['mass']}")
    ax.legend(loc="upper right", fontsize=8)
    show(fig, f"{OUT}/stage4_graph.png")
    print(f"[4 GRAPH] FINAL = {res['mass']} GeV -> {v.detail}   (langgraph={'yes' if HAVE else 'fallback'})")
    discovery(res, f"STAGE 4 · DISCOVERY: {res['mass']} GeV excess, Z={res['significance']:.1f}σ -> claim")
    return res

# ------------------------------------------------- STAGE 5: THE LLM SWAP -----
def stage5():
    diff = '''
  # STUB brain (stages 1-4)                      # LLM brain (one-line swap)
  # -------------------------------              # ---------------------------------
  def plan(state):                               def plan(state):
      return MENU[state["step"]]                     resp = llm(f"next window, tried={state['trace']}")
  def judge(result):                               return parse_window(resp)
      off = abs(result["mass"]-TRUTH)            # judge() STAYS the unbribeable oracle --
      return OracleResult(off<=1.0, ...)         # you never let the LLM grade itself.
'''
    print("[5 SWAP] the loop is identical; only the brain changes:"); print(diff)
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            ans = OpenAI().chat.completions.create(model="gpt-4o-mini",
                messages=[{"role":"user","content":"One word: what should a Higgs mass fit be graded against?"}]
                ).choices[0].message.content
            print(f"[5 SWAP] live LLM said: {ans.strip()}")
        except Exception as e:
            print(f"[5 SWAP] (live call skipped: {type(e).__name__})")
    else:
        print("[5 SWAP] no OPENAI_API_KEY -> diff only. The graph from stage 4 is unchanged.")

if __name__ == "__main__":
    import sys
    which = [int(x) for x in sys.argv[1:]] or [0,1,2,3,4,5]
    agent_best = None
    for s in sorted(which):
        if s == 0: stage0()
        elif s == 1:
            r = stage1(); discovery(r, f"STAGE 1 · DISCOVERY: {r['mass']} GeV excess, Z={r['significance']:.1f}σ")
        elif s == 2: agent_best = stage2()
        elif s == 3:
            if agent_best is None: agent_best = stage2()
            stage3(agent_best)
        elif s == 4: stage4()
        elif s == 5: stage5()
    print("\nplots in", OUT)
