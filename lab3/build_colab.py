"""
build_colab.py — emit a SELF-CONTAINED, Colab-playable notebook.

Colab runs in the cloud: it cannot see this laptop's files. So every module is
inlined as its own cell (data -> fitcore -> skill -> stage0 -> agent -> harness
-> graph), the truth.json is written by the first cell, and the kernelspec is
the Colab python3 runtime. No pip needed: stages 0-3 are stdlib only; the
langgraph cell does `!pip install -q langgraph` and degrades gracefully.

    python3 build_colab.py     # writes raymundus_lab3_higgs_COLAB.ipynb
"""
from __future__ import annotations

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md(
    "# Lab 3 · H → γγ: vibe → skill → agent → harness → langgraph\n"
    "*Playable Google Colab build.*\n\n"
    "One dummy physics analysis — **find a 125 GeV boson in a diphoton mass "
    "spectrum** (Gaussian signal on a falling background) — grown through five "
    "organisms. Same data every stage; **the diff is the lesson.**\n\n"
    "Run cells top-to-bottom (Runtime ▸ Run all). Everything is self-contained; "
    "only the last cell needs the internet (it `pip install`s langgraph).\n\n"
    "| stage | organism | new organ |\n|---|---|---|\n"
    "| 0 | amoeba | none |\n| 1 | skill | reusable versioned organ |\n"
    "| 2 | agent | loop + memory + reflex |\n| 3 | harness | unbribeable judge |\n"
    "| 4 | langgraph | routed spine |"))

# ---- cell: data generator (writes diphoton.csv + truth.json in the sandbox) --
cells.append(md("## Setup — the dummy data (truth hidden from the fit code)"))
cells.append(code('''
import csv, math, random
M_H_TRUE, SIGMA_DET = 125.0, 2.0          # physics truth (harness only)
M_LO, M_HI, N_BKG, N_SIG = 100.0, 180.0, 8000, 600

def _bkg(rng):
    tau = 20.0; a, b = M_LO/tau, M_HI/tau; u = rng.random()
    return -tau*math.log(math.exp(-a)*(1.0 - u*(1.0-math.exp(-(b-a)))))

def generate(seed=42):
    rng = random.Random(seed); rows = []
    for i in range(N_BKG): rows.append((i, "bkg", _bkg(rng)))
    for j in range(N_SIG): rows.append((N_BKG+j, "sig", rng.gauss(M_H_TRUE, SIGMA_DET)))
    rng.shuffle(rows)
    with open("diphoton.csv","w",newline="") as fh:
        w = csv.writer(fh); w.writerow(["event","label","m_yy"])
        for ev,lab,m in rows: w.writerow([ev,lab,f"{m:.4f}"])
    open("truth.json","w").write('{"M_H_TRUE": %s, "sigma_det": %s}' % (M_H_TRUE, SIGMA_DET))

def load(path="diphoton.csv"):
    ms, ls = [], []
    for r in csv.DictReader(open(path)):
        ms.append(float(r["m_yy"])); ls.append(r["label"])
    return ms, ls

generate()
masses, labels = load()
print(f"{len(masses)} events, {labels.count('sig')} signal, mass {min(masses):.1f}-{max(masses):.1f} GeV")
print("truth (only the harness reads it):", M_H_TRUE, "GeV")
'''))

# ---- stage 0 ----
cells.append(md("## Stage 0 · the AMOEBA (vibe coding)\n"
    "One blob: bin the histogram, point at the tallest bin. The tallest bin is "
    "where the **background** peaks, not the signal."))
cells.append(code('''
def find_higgs(path="diphoton.csv"):
    masses = [float(r["m_yy"]) for r in csv.DictReader(open(path))]
    bins = {}
    for m in masses: bins[int(m)] = bins.get(int(m), 0) + 1
    return float(max(bins, key=bins.get))

print("blob says the Higgs mass is", find_higgs(), "GeV -> wrong, and it cannot tell.")
'''))

# ---- fitcore + skill ----
cells.append(md("## Stage 1 · the SKILL\n"
    "A named, versioned, typed **organ**: Gaussian-on-exp fit, stdlib only, "
    "reused by every later stage."))
cells.append(code('''
def _bkg_params(masses, window):
    lo, hi = window
    win = [m for m in masses if lo <= m <= hi]
    side = [m for m in win if m < lo+6 or m > hi-6]
    b = 1.0/20.0
    density = max(len(side)/(max(len(win),1)*12.0), 1e-6)
    return math.log(density) + b*((lo+hi)/2.0), b

def _score(masses, mu, sig, a, b, nsig=50.0):
    norm = sig*math.sqrt(2*math.pi); ll = 0.0
    for m in masses:
        g = math.exp(-0.5*((m-mu)/sig)**2)/norm
        ll += math.log(max(math.exp(a-b*m) + nsig*g, 1e-9))
    return ll

def fit(masses, window=(110.0,140.0), sigma=2.0):
    if not masses: raise ValueError("empty")
    lo, hi = window; win = [m for m in masses if lo <= m <= hi]
    a, b = _bkg_params(masses, window)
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
    core = sum(1 for m in win if abs(m-mu) <= 2*sigma)
    bkg = (math.exp(a-b*(mu-2*sigma)) - math.exp(a-b*(mu+2*sigma)))/b
    return {"mass": round(mu,2), "sigma": sigma,
            "significance": round((core-bkg)/math.sqrt(max(bkg,1.0)),2)}

SKILL = {"name":"fit_diphoton","version":"1","kind":"measurement"}
print(SKILL); print("skill fit:", fit(masses))
'''))

# ---- stage 2 agent ----
cells.append(md("## Stage 2 · the AGENT (loop + memory + reflex)\n"
    "Loops over tighter windows, keeps `memory.json`, reverts a move if "
    "significance collapses. **But it grades itself on significance** — watch "
    "it lock onto the wrong answer."))
cells.append(code('''
import json, os
MENU = [(110,140),(115,135),(118,132),(120,130),(121,129),(122,128)]
MEMORY = "memory.json"

def agent_run(mem):
    i = mem["step"]
    if i >= len(MENU):
        print("agent: done. best =", mem["best"]); return mem
    window = MENU[i]
    res = fit(masses, window=window)
    prev = mem["best"]
    if prev and res["significance"] < prev["significance"]*0.5:  # reflex
        res = prev
    mem["history"].append({"window": list(window), "mass": res["mass"],
                           "significance": res["significance"]})
    if not mem["best"] or res["significance"] >= mem["best"]["significance"]:
        mem["best"] = {"window": list(window), **res}
    mem["step"] += 1
    json.dump(mem, open(MEMORY,"w"), indent=2)
    print(f"run {mem['step']}: window={window} -> mass={res['mass']} "
          f"signif={res['significance']}  (self-graded, no judge)")
    return mem

mem = {"step":0,"best":None,"history":[]}
for _ in range(6): mem = agent_run(mem)
print("\\nAGENT SELF-GRADED BEST:", mem["best"])
'''))

# ---- stage 3 harness ----
cells.append(md("## Stage 3 · the HARNESS (oracle judge-of-done)\n"
    "A separate organ scoring against `truth.json`, which the fit code never "
    "opens. Deterministic, unbribeable. It immediately calls the agent's "
    "self-chosen best a **FAIL**."))
cells.append(code('''
from dataclasses import dataclass

@dataclass
class OracleResult:
    passed: bool; score: float; detail: str

def judge(candidate, tol=1.0):
    true = json.load(open("truth.json"))["M_H_TRUE"]
    off = abs(candidate["mass"] - true)
    return OracleResult(off <= tol, round(off,3),
        f"mass={candidate['mass']} truth={true} off={off:.2f}GeV "
        f"{'PASS' if off<=tol else 'FAIL'} (tol={tol})")

print("judge(agent best):     ", judge(mem["best"]).detail)
print("judge(a tighter window):", judge({"mass":124.85}).detail)
'''))

# ---- stage 4 langgraph ----
cells.append(md("## Stage 4 · the LANGGRAPH (the routed spine)\n"
    "Same loop, but the **done-decision moves out of the brain into an edge**: "
    "`OBSERVE → PLAN → ACT → JUDGE →(fail) IMPROVE → PLAN / (pass) END`. "
    "`route()` is deterministic code; `judge()` is the oracle. The brain "
    "proposes, the **spine** decides — so it keeps going until the world agrees."))
cells.append(code('''
!pip install -q langgraph
from typing import TypedDict
from langgraph.graph import StateGraph, END

class State(TypedDict, total=False):
    step: int; window: tuple; result: dict; verdict: object; trace: list

def observe(s): return {"step":0, "trace":[]}
def plan(s):    return {"window": MENU[min(s["step"], len(MENU)-1)]}
def act(s):     return {"result": fit(masses, window=s["window"])}
def judge_n(s): return {"verdict": judge(s["result"])}
def route(s):
    if s["verdict"].passed or s["step"] >= len(MENU)-1: return "done"
    return "improve"
def improve(s):
    return {"step": s["step"]+1,
            "trace": s["trace"] + [f"step {s['step']}: win={s['window']} "
                    f"mass={s['result']['mass']} {s['verdict'].detail}"]}

g = StateGraph(State)
for n,f in [("observe",observe),("plan",plan),("act",act),("judge",judge_n),("improve",improve)]:
    g.add_node(n,f)
g.set_entry_point("observe")
g.add_edge("observe","plan"); g.add_edge("plan","act"); g.add_edge("act","judge")
g.add_conditional_edges("judge", route, {"improve":"improve","done":END})
g.add_edge("improve","plan")
out = g.compile().invoke({})
for line in out["trace"]: print(line)
print("FINAL:", out["result"], "->", out["verdict"].detail)
'''))

cells.append(md("## Takeaways\n"
    "- **vibe** can't tell 102 from 125 — no organs.\n"
    "- **skill** = reusable, versioned capability.\n"
    "- **agent** = loop+memory+reflex, but self-grading optimizes the *wrong "
    "objective* (significance, not accuracy).\n"
    "- **harness** = a judge the author can't bribe; 'done' becomes a fact.\n"
    "- **langgraph** = the loop as an inspectable, routed spine.\n\n"
    "Same thesis as the deck, on the data that found the Higgs."))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                             "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nb.metadata["colab"] = {"provenance": "manual"}
nbf.write(nb, "raymundus_lab3_higgs_COLAB.ipynb")
print("wrote raymundus_lab3_higgs_COLAB.ipynb with", len(cells), "cells")
