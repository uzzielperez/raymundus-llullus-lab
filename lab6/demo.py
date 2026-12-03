"""
demo.py -- LIVE demo: vibe -> skill -> agent -> harness -> langgraph (closed loop).

One running example: find a 125 GeV Higgs in a diphoton mass spectrum.
Each stage prints what it does and writes a plot to out/. Run with:

    python3 demo.py            # all stages
    python3 demo.py 0 1 2 3 4  # just those stages

The 'brain' is a stub (no API key). The final stage is a CLOSED LOOP: the graph
routes on the unbribeable oracle and iterates until the world agrees.
"""
from __future__ import annotations
import csv, math, os, random, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
M_H_TRUE, SIGMA = 125.0, 2.0          # hidden truth -- read ONLY by the judge
M_LO, M_HI, NB, NS = 100.0, 180.0, 8000, 600

# ------------------------------------------------------------------- data ----
def _bkg(rng):
    tau = 20.0; a, b = M_LO/tau, M_HI/tau; u = rng.random()
    return -tau*math.log(math.exp(-a)*(1.0 - u*(1.0-math.exp(-(b-a)))))

def make_data(seed=42):
    rng = random.Random(seed)
    bkg = [_bkg(rng) for _ in range(NB)]
    sig = [rng.gauss(M_H_TRUE, SIGMA) for _ in range(NS)]
    return bkg + sig

MASS = make_data()

def spectrum(ax, title=""):
    ax.hist(MASS, bins=80, range=(100,180), color="#c6dbef", edgecolor="white")
    ax.axvline(M_H_TRUE, c="k", ls="--", lw=1.2)
    ax.set_xlabel("m_yy [GeV]"); ax.set_title(title)

# --------------------------------------------------------- STAGE 0: VIBE -----
def stage0():
    bins = {}
    for m in MASS: bins[int(m)] = bins.get(int(m), 0) + 1
    blob = float(max(bins, key=bins.get))
    fig, ax = plt.subplots(figsize=(7,3)); spectrum(ax, f"STAGE 0 vibe blob -> {blob:.0f} GeV (the BACKGROUND peak)")
    ax.axvline(blob, c="#e6550d", lw=2)
    plt.tight_layout(); plt.savefig(f"{OUT}/stage0_vibe.png"); plt.close()
    print(f"[0 VIBE]  tallest bin = {blob:.0f} GeV  (truth 125) -- wrong, and it cannot tell.")
    return blob

# -------------------------------------------------------- STAGE 1: SKILL -----
def _bkg_params(masses, window):
    lo,hi = window; win=[m for m in masses if lo<=m<=hi]
    side=[m for m in win if m<lo+6 or m>hi-6]; b=1.0/20.0
    dens=max(len(side)/(max(len(win),1)*12.0),1e-6)
    return math.log(dens)+b*((lo+hi)/2.0), b
def _score(ms,mu,sig,a,b,nsig=50.0):
    norm=sig*math.sqrt(2*math.pi); ll=0.0
    for m in ms:
        g=math.exp(-0.5*((m-mu)/sig)**2)/norm
        ll+=math.log(max(math.exp(a-b*m)+nsig*g,1e-9))
    return ll
def fit(masses, window=(110.0,140.0), sigma=2.0):
    lo,hi=window; win=[m for m in masses if lo<=m<=hi]
    a,b=_bkg_params(masses,window); best=(-1e18,(lo+hi)/2.0); mu=lo
    while mu<=hi:
        s=_score(win,mu,sigma,a,b)
        if s>best[0]: best=(s,mu)
        mu+=0.5
    mu0=best[1]; mu=mu0-0.5
    while mu<=mu0+0.5:
        s=_score(win,mu,sigma,a,b)
        if s>best[0]: best=(s,mu)
        mu+=0.05
    mu=best[1]; core=sum(1 for m in win if abs(m-mu)<=2*sigma)
    bkg=(math.exp(a-b*(mu-2*sigma))-math.exp(a-b*(mu+2*sigma)))/b
    return {"mass":round(mu,2),"sigma":sigma,"significance":round((core-bkg)/math.sqrt(max(bkg,1.0)),2)}

SKILL = {"name":"fit_diphoton","version":"1","kind":"measurement",
         "description":"Fit a Gaussian bump on an exponential background.",
         "parameters":{"type":"object","properties":{
             "masses":{"type":"array"},"window":{"type":"array"}},"required":["masses"]}}
REGISTRY = {SKILL["name"]: fit}

def planner(task):
    print(f"[1 SKILL] planner reads task: {task!r}")
    print(f"[1 SKILL] available skills:   {list(REGISTRY)}")
    choice = SKILL["name"]
    print(f"[1 SKILL] planner chooses:    {choice}")
    return choice

def stage1():
    print("[1 SKILL] contract:", json.dumps({k:SKILL[k] for k in ("name","version","kind")}))
    name = planner("find the resonance in the diphoton mass")
    res = REGISTRY[name](MASS, window=(110.0,140.0))
    fig, ax = plt.subplots(figsize=(7,3)); spectrum(ax, f"STAGE 1 skill (called by name) -> {res['mass']:.1f} GeV")
    ax.axvline(res["mass"], c="#31a354", lw=2)
    plt.tight_layout(); plt.savefig(f"{OUT}/stage1_skill.png"); plt.close()
    print(f"[1 SKILL] fit = {res['mass']} GeV  (close -- but cannot verify itself)")
    return res

# -------------------------------------------------------- STAGE 2: AGENT -----
MENU = [(110,140),(115,135),(118,132),(120,130),(121,129),(122,128)]
def stage2():
    mem = {"step":0,"best":None,"history":[]}
    print("[2 AGENT] loop OBSERVE->PLAN->ACT->IMPROVE, self-graded on significance:")
    for i in range(6):
        window = MENU[i]
        res = REGISTRY["fit_diphoton"](MASS, window=window)   # ACT = call skill by name
        prev = mem["best"]
        if prev and res["significance"] < prev["significance"]*0.5: res = prev   # reflex
        if not mem["best"] or res["significance"] >= mem["best"]["significance"]:
            mem["best"] = {"window":list(window), **res}
        mem["history"].append({"mass":res["mass"],"significance":res["significance"]})
        print(f"[2 AGENT]   run {i+1}: window={window} mass={res['mass']} signif={res['significance']}")
    best = mem["best"]
    ms=[h["mass"] for h in mem["history"]]; sg=[h["significance"] for h in mem["history"]]
    fig,ax=plt.subplots(1,2,figsize=(9,3))
    ax[0].plot(range(1,7),ms,"o-",c="#31a354"); ax[0].axhline(M_H_TRUE,c="k",ls="--")
    ax[0].set_title("accuracy improves"); ax[0].set_xlabel("run"); ax[0].set_ylabel("mass")
    ax[1].plot(range(1,7),sg,"s-",c="#e6550d"); ax[1].set_title("but SELF-GRADE (signif) falls")
    ax[1].set_xlabel("run")
    plt.tight_layout(); plt.savefig(f"{OUT}/stage2_agent.png"); plt.close()
    print(f"[2 AGENT] self-graded BEST = {best['mass']} GeV  <- locked the LOOSEST window (wrong objective)")
    return best

# ------------------------------------------------------- STAGE 3: HARNESS ----
from dataclasses import dataclass
@dataclass
class OracleResult: passed: bool; score: float; detail: str
def judge(candidate, tol=1.0):
    true = M_H_TRUE          # in the real lab this is read from truth.json by ONLY this fn
    off = abs(candidate["mass"] - true)
    return OracleResult(off<=tol, round(off,3),
        f"mass={candidate['mass']} truth={true} off={off:.2f}GeV {'PASS' if off<=tol else 'FAIL'}")
def stage3(agent_best):
    v_best = judge(agent_best)
    v_tight = judge({"mass": REGISTRY["fit_diphoton"](MASS, window=(122,128))["mass"]})
    print(f"[3 HARNESS] judge(agent best):       {v_best.detail}")
    print(f"[3 HARNESS] judge(tighter window):   {v_tight.detail}")
    fig,ax=plt.subplots(figsize=(7,2.4))
    for i,(m,v) in enumerate([(agent_best["mass"],v_best),(124.85,v_tight)]):
        c="#2ca02c" if v.passed else "#d62728"
        ax.scatter([m],[i],s=200,c=c); ax.text(m,i+0.2,v.detail,ha="center",fontsize=8,color=c)
    ax.axvline(M_H_TRUE,c="k",ls="--"); ax.set_yticks([0,1]); ax.set_yticklabels(["agent best","tighter"])
    ax.set_xlim(122,126); ax.set_title("STAGE 3 harness reads truth.json and grades honestly")
    plt.tight_layout(); plt.savefig(f"{OUT}/stage3_harness.png"); plt.close()
    return v_best

# ----------------------------------------------------- STAGE 4: LANGGRAPH ----
def stage4():
    try:
        from langgraph.graph import StateGraph, END
        HAVE = True
    except ImportError:
        HAVE = False
    class State: pass
    steps = []
    def run():
        for i,window in enumerate(MENU):
            res = REGISTRY["fit_diphoton"](MASS, window=window)
            v = judge(res)
            steps.append((window,res["mass"],v.passed))
            print(f"[4 GRAPH] step {i}: win={window} mass={res['mass']} {v.detail}")
            if v.passed:
                print(f"[4 GRAPH] ORACLE PASS -> route to END (closed loop stops on the world, not a vibe)")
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
        def route(s):
            if s["verdict"].passed or s["step"]>=len(MENU)-1: return "done"
            return "improve"
        def improve(s): return {"step":s["step"]+1,
            "trace":s["trace"]+[f"step {s['step']}: win={s['window']} mass={s['result']['mass']} {s['verdict'].detail}"]}
        g=StateGraph(S)
        for n,f in [("observe",observe),("plan",plan),("act",act),("judge",judge_n),("improve",improve)]:
            g.add_node(n,f)
        g.set_entry_point("observe")
        g.add_edge("observe","plan"); g.add_edge("plan","act"); g.add_edge("act","judge")
        g.add_conditional_edges("judge",route,{"improve":"improve","done":END})
        g.add_edge("improve","plan")
        out=g.compile().invoke({})
        for line in out["trace"]: print("[4 GRAPH]", line)
        res, v = out["result"], out["verdict"]
    else:
        res, v = run()
    fig,ax=plt.subplots(figsize=(7,3))
    spectrum(ax, f"STAGE 4 CLOSED LOOP -> {res['mass']} GeV  {v.detail.split()[-1]}")
    ax.axvline(res["mass"], c="#6a51a3", lw=2)
    plt.tight_layout(); plt.savefig(f"{OUT}/stage4_graph.png"); plt.close()
    print(f"[4 GRAPH] FINAL = {res['mass']} GeV -> {v.detail}   (langgraph={'yes' if HAVE else 'fallback'})")
    return res

# ------------------------------------------------- STAGE 5: THE LLM SWAP -----
def stage5():
    """The loop is the SAME. Only the brain changes: a stub -> a real LLM call.
    plan() and judge() are the two functions you swap. No key here -> we show the
    exact diff and, if OPENAI_API_KEY is set, actually call it."""
    diff = '''
  # STUB brain (what stages 1-4 use)            # LLM brain (one-line swap)
  # ---------------------------------            ---------------------------------
  def plan(state):                               def plan(state):
      return MENU[state["step"]]                     resp = llm(
  def judge(result):                                   f"next window to try, tried={state['trace']}")
      off = abs(result["mass"]-TRUTH)                return parse_window(resp)
      return OracleResult(off<=1.0, ...)         # judge() STAYS the unbribeable oracle --
                                                 # you never let the LLM grade itself.
'''
    print("[5 SWAP] the loop is identical; only the brain changes:"); print(diff)
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        try:
            from openai import OpenAI
            client = OpenAI()
            def llm(prompt):
                return client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role":"user","content":prompt}]).choices[0].message.content
            ans = llm("One word: what should a Higgs mass fit be graded against?")
            print(f"[5 SWAP] live LLM said: {ans.strip()}")
        except Exception as e:
            print(f"[5 SWAP] (live call skipped: {type(e).__name__})")
    else:
        print("[5 SWAP] no OPENAI_API_KEY -> showing the diff only. The graph from stage 4 is unchanged.")

if __name__ == "__main__":
    import sys
    which = [int(x) for x in sys.argv[1:]] or [0,1,2,3,4,5]
    agent_best = None
    for s in sorted(which):
        if s == 0: stage0()
        elif s == 1: stage1()
        elif s == 2: agent_best = stage2()
        elif s == 3:
            if agent_best is None: agent_best = stage2()
            stage3(agent_best)
        elif s == 4: stage4()
        elif s == 5: stage5()
    print("\nplots in", OUT)
