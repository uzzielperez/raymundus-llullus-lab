# Raymundus Llullus -- Lab 3 (organ ladder) + Lab 4 (discovery without truth)


==============================================================================
# LAB 3 · From a vibe blob to a verifiable spine (H->gamma gamma)
==============================================================================

Self-contained source of both notebooks, flattened to plain text for an
LLM to read or re-create. Markdown cells are prose; ```python blocks are
runnable code, in execution order.

# Lab 3 · H → γγ — from a vibe blob to a spine, with an improvement loop
*Playable Google Colab build · walk-through edition*

We hide a **125 GeV boson** in a diphoton mass spectrum (a Gaussian bump on a falling background) and grow an organism until it *finds* it — five organisms, same data, **the diff is the lesson**. Then we run an **improvement loop** that critiques and revises a fit, so you watch an agent get better *without* the model changing.

**Run ▸ Run all.** Only the last cell needs the internet (`pip install langgraph`); everything before is pure Python + matplotlib.

| stage | organism | new organ | what it gets |
|---|---|---|---|
| 0 | amoeba | none | 102 GeV (wrong, no idea) |
| 1 | skill | reusable versioned organ | a real fit |
| 2 | agent | loop + memory + reflex | locks the wrong answer |
| 3 | harness | unbribeable judge | the truth check |
| 4 | langgraph | routed spine | iterates until the world agrees |

## 0 · The data — and the secret in `truth.json`

Two populations, one observable: the diphoton invariant mass `m_γγ`.

- **background** — a steeply falling continuum `∝ exp(-m/20)`, 8000 events. This is the boring physics that dwarfs the signal.
- **signal** — a Gaussian at **M_H = 125 GeV** (σ ≈ 2 GeV), 600 events. The thing we are hunting.

The honest trick: the **mass truth lives in `truth.json`, and only the harness (stage 3) is allowed to open it.** The fit code never sees 125. That separation is the whole point of an *unbribeable* judge — the same rule as the lab's `A_TRUE` and the `evals/coding/oracles` in the higgs repo.

Read the cell below, then run it: it writes `diphoton.csv` (the data the agent may touch) and `truth.json` (the secret it may not).

```python
import csv, math, random, json
import matplotlib.pyplot as plt

M_H_TRUE, SIGMA_DET = 125.0, 2.0      # the secret -> written to truth.json
M_LO, M_HI, N_BKG, N_SIG = 100.0, 180.0, 8000, 600

def _bkg(rng):                        # inverse-CDF of exp(-m/20) on [M_LO,M_HI]
    tau = 20.0; a, b = M_LO/tau, M_HI/tau; u = rng.random()
    return -tau*math.log(math.exp(-a)*(1.0 - u*(1.0-math.exp(-(b-a)))))

def sample_bkg(rng, n):
    """pure SM diphoton CONTINUUM (background MC) -- no Higgs anywhere."""
    return [_bkg(rng) for _ in range(n)]

def generate(seed=42):
    rng = random.Random(seed); rows = []
    for i in range(N_BKG): rows.append((i, "bkg", _bkg(rng)))
    for j in range(N_SIG): rows.append((N_BKG+j, "sig", rng.gauss(M_H_TRUE, SIGMA_DET)))
    rng.shuffle(rows)
    with open("diphoton.csv","w",newline="") as fh:
        w = csv.writer(fh); w.writerow(["event","label","m_yy","is_data"])
        for ev,lab,m in rows: w.writerow([ev,lab,f"{m:.4f}",1])
    # THE SECRET. Only harness.judge() opens this file. The fit code never does.
    json.dump({"M_H_TRUE": M_H_TRUE, "sigma_det": SIGMA_DET}, open("truth.json","w"))

def load(path="diphoton.csv"):
    ms, ls = [], []
    for r in csv.DictReader(open(path)):
        ms.append(float(r["m_yy"])); ls.append(r["label"])
    return ms, ls

generate()
masses, labels = load()
# the SM PREDICTION: a big independent background-only MC sample (no Higgs).
# This is what a real analysis normalises and subtracts to see the excess.
mc_bkg = sample_bkg(random.Random(2024), 2000000)
print(f"DATA: {len(masses)} events, {labels.count('sig')} signal, mass {min(masses):.1f}-{max(masses):.1f} GeV")
print(f"SM diphoton MC (prediction): {len(mc_bkg)} background-only events (no Higgs)")
print("truth.json (harness only):", open('truth.json').read())
```

### What the spectrum actually looks like
The bump is *there* but tiny on top of a huge falling background. A human sees it at ~125; a naive program points at the tallest bin (the background peak near 100). That gap is Act 0.

```python
fig, ax = plt.subplots(figsize=(9,4.2))
ax.hist(masses, bins=80, range=(100,180), color="#9ecae1", edgecolor="white", label="all events")
sig = [m for m,l in zip(masses,labels) if l=="sig"]
ax.hist(sig, bins=80, range=(100,180), color="#d62728", alpha=.8, label="signal (H)")
ax.axvline(M_H_TRUE, ls="--", c="k", lw=1.2)
ax.text(M_H_TRUE+0.6, ax.get_ylim()[1]*0.9, "truth = 125 GeV\n(only the harness knows)", fontsize=9)
ax.set_xlabel("diphoton mass $m_{\\gamma\\gamma}$ [GeV]"); ax.set_ylabel("events")
ax.set_title("the dummy analysis: a 125 GeV bump on a falling background"); ax.legend()
plt.tight_layout(); plt.show()
```

## 1 · Stage 0 — the AMOEBA (vibe coding)

The most common way people 'do analysis' with an LLM: one blob, no organs. Bin the histogram, point at the tallest bin, call it the mass. No fit, no background model, no memory, no verification.

Run it. It prints a confident number and says *done*. That number is wrong, and the blob has no organ that could tell it so.

```python
def find_higgs(path="diphoton.csv"):
    ms = [float(r["m_yy"]) for r in csv.DictReader(open(path))]
    bins = {}
    for m in ms: bins[int(m)] = bins.get(int(m),0)+1
    return float(max(bins, key=bins.get))

blob = find_higgs()
print("blob says the Higgs mass is", blob, "GeV -> wrong, and it cannot tell.")

fig, ax = plt.subplots(figsize=(9,3.6))
ax.hist(masses, bins=80, range=(100,180), color="#c6dbef", edgecolor="white")
ax.axvline(blob, c="#e6550d", lw=2); ax.axvline(M_H_TRUE, c="k", ls="--", lw=1.2)
ax.text(blob, ax.get_ylim()[1]*.6, f" blob: {blob:.0f}", color="#e6550d")
ax.text(M_H_TRUE, ax.get_ylim()[1]*.45, " truth: 125", color="k")
ax.set_title("the amoeba points at the BACKGROUND peak, not the signal")
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); plt.tight_layout(); plt.show()
```

## 2 · Stage 1 — the SKILL (a tool a planner can *discover and call*)

A **skill** is not just a function. It is a capability that advertises itself: a **name**, a **version**, a **JSON-schema contract** (what it takes, what it returns) and a **docstring a planner can read to decide *when* to call it.** That is what makes it a *tool* rather than a blob: the same `fit_diphoton` is later called by the agent, the harness and the graph **by name** — the skill is the unit that survives being moved between organisms.

Run it: first we *register* the skill (its schema), then a tiny planner looks at the task, *chooses* the skill, and *invokes* it by name — exactly how a tool-calling agent works. It lands near 125, but has no idea whether it is right.

```python
def _bkg_params(masses, window):
    lo,hi = window; win=[m for m in masses if lo<=m<=hi]
    side=[m for m in win if m<lo+6 or m>hi-6]; b=1.0/20.0
    density=max(len(side)/(max(len(win),1)*12.0),1e-6)
    return math.log(density)+b*((lo+hi)/2.0), b

def _score(ms,mu,sig,a,b,nsig=50.0):
    norm=sig*math.sqrt(2*math.pi); ll=0.0
    for m in ms:
        g=math.exp(-0.5*((m-mu)/sig)**2)/norm
        ll+=math.log(max(math.exp(a-b*m)+nsig*g,1e-9))
    return ll

def fit(masses, window=(110.0,140.0), sigma=2.0):
    if not masses: raise ValueError("empty")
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
    return {"mass":round(mu,2),"sigma":sigma,
            "significance":round((core-bkg)/math.sqrt(max(bkg,1.0)),2)}

SKILL={"name":"fit_diphoton","version":"1","kind":"measurement",
       "description":"Fit a Gaussian signal bump on an exponential background; "
                     "returns the bump mass, width and local significance.",
       "parameters":{"type":"object","properties":{
           "masses":{"type":"array","description":"diphoton masses [GeV]"},
           "window":{"type":"array","description":"[lo,hi] fit window [GeV]"}},
           "required":["masses"]}}
REGISTRY={SKILL["name"]:fit}                 # the planner's tool table

def planner(task):                           # a stub "brain": pick a tool by name
    print("  planner reads task:", task)
    print("  available skills:  ", list(REGISTRY))
    choice=SKILL["name"]                     # (a real planner/LLM chooses here)
    print("  planner chooses:   ", choice)
    return choice

print("SKILL CONTRACT:"); print(json.dumps(SKILL,indent=2))
name=planner("find the resonance in the diphoton mass")
skill=REGISTRY[name](masses, window=(110.0,140.0))   # invoked BY NAME
print("skill fit:", skill)

fig, ax = plt.subplots(figsize=(9,3.6))
ax.hist(masses, bins=80, range=(100,180), color="#c6dbef", edgecolor="white")
ax.axvline(skill["mass"], c="#31a354", lw=2); ax.axvline(M_H_TRUE, c="k", ls="--", lw=1.2)
ax.text(skill["mass"], ax.get_ylim()[1]*.6, f" skill: {skill['mass']:.1f}", color="#31a354")
ax.text(M_H_TRUE, ax.get_ylim()[1]*.45, " truth: 125", color="k")
ax.set_title("the skill fits a bump — close, but it cannot verify itself")
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); plt.tight_layout(); plt.show()
```

## 3 · Stage 2 — the AGENT (a loop that *calls the skill as a tool*)

A skill is one call. An **agent** is a *loop around the skills*: **OBSERVE → PLAN → ACT → IMPROVE**, where ACT means *invoke a registered skill by name*, with **memory** (`memory.json`) carried between runs and a **reflex** that reverts a bad move. The difference from stage 1 is not the fit — it is that something now *decides which tool to call, remembers the last try, and calls again.*

Watch the trap: the agent grades **itself** on *significance*. Significance is highest in the loosest window (most events), so it locks onto the wrong answer and stops. Self-grading optimizes the wrong objective — which is exactly why we need a separate judge (stage 4).

```python
MENU=[(110,140),(115,135),(118,132),(120,130),(121,129),(122,128)]
MEMORY="memory.json"
def agent_run(mem):
    i=mem["step"]
    if i>=len(MENU): return mem
    window=MENU[i]
    res=REGISTRY["fit_diphoton"](masses,window=window)   # ACT = call the skill by name
    prev=mem["best"]
    if prev and res["significance"]<prev["significance"]*0.5: res=prev   # reflex
    mem["history"].append({"window":list(window),"mass":res["mass"],
                           "significance":res["significance"]})
    if not mem["best"] or res["significance"]>=mem["best"]["significance"]:
        mem["best"]={"window":list(window),**res}
    mem["step"]+=1; json.dump(mem,open(MEMORY,"w"),indent=2)
    print(f"run {mem['step']}: window={window} -> mass={res['mass']} "
          f"signif={res['significance']}  (self-graded, no judge)")
    return mem

mem={"step":0,"best":None,"history":[]}
for _ in range(6): mem=agent_run(mem)
print("\nAGENT SELF-GRADED BEST:", mem["best"])

import numpy as np
h=mem["history"]; ms=[x["mass"] for x in h]; sg=[x["significance"] for x in h]
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
ax[0].plot(range(1,len(ms)+1),ms,"o-",c="#31a354"); ax[0].axhline(M_H_TRUE,c="k",ls="--")
ax[0].set_title("accuracy improves each run..."); ax[0].set_xlabel("run"); ax[0].set_ylabel("mass")
ax[1].plot(range(1,len(sg)+1),sg,"s-",c="#e6550d")
ax[1].set_title("...but the SELF-GRADE (significance) falls"); ax[1].set_xlabel("run")
ax[1].set_ylabel("significance")
plt.tight_layout(); plt.show()
print("agent keeps the FIRST (loosest, least accurate) window because that scored highest.")
```

## 4 · Stage 3 — the HARNESS (the unbribeable judge)

The fix for self-grading is a **separate organ** that scores a candidate against physics truth — and that truth lives in `truth.json`, which the fit code never opens. Deterministic, no LLM, the author never judges its own output. This is the same `oracle` pattern as `evals/coding/oracles`.

Run it: it immediately calls the agent's self-chosen best a **FAIL**, and a tighter window a **PASS**.

```python
from dataclasses import dataclass
@dataclass
class OracleResult:
    passed: bool; score: float; detail: str

def judge(candidate, tol=1.0):
    true = json.load(open("truth.json"))["M_H_TRUE"]   # ONLY the harness reads this
    off = abs(candidate["mass"]-true)
    return OracleResult(off<=tol, round(off,3),
        f"mass={candidate['mass']} truth={true} off={off:.2f}GeV "
        f"{'PASS' if off<=tol else 'FAIL'} (tol={tol})")

print("judge(agent best):      ", judge(mem["best"]).detail)
print("judge(a tighter window):", judge({"mass":124.85}).detail)

fig,ax=plt.subplots(figsize=(9,3.2))
cands=[mem["best"]["mass"],124.85]
for i,m in enumerate(cands):
    v=judge({"mass":m}); c="#31a354" if v.passed else "#d62728"
    ax.scatter([m],[i],s=220,c=c,zorder=3)
    ax.text(m, i+0.18, v.detail, ha="center", fontsize=9, color=c)
ax.axvline(M_H_TRUE,c="k",ls="--"); ax.set_yticks(range(len(cands)))
ax.set_yticklabels(["agent best","tighter window"]); ax.set_xlim(122,126)
ax.set_title("the harness reads truth.json and grades honestly")
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); plt.tight_layout(); plt.show()
```

## 5 · Stage 4 — the LANGGRAPH (the agent's loop, made *explicit*)

The stage-2 agent's loop lives in Python `for`-loops and `if`s — invisible, buried in code. A **StateGraph** lifts that same loop into a *declared object*: each step is a **node**, each transition an **edge**, and the done-decision becomes a **routed conditional edge** you can see and draw:

`OBSERVE → PLAN → ACT → JUDGE →(fail) IMPROVE → PLAN / (pass) END`

Three things become inspectable that were vibes before: (1) the **control flow** is the graph, not a hidden loop; (2) `route()` is deterministic code, not the model's mood; (3) `judge()` is the unbribeable oracle, so the **brain proposes and the spine decides** — the graph keeps going until the world agrees, which the self-graded agent could not. (Needs internet for `pip install langgraph`.)

```python
!pip install -q langgraph
from typing import TypedDict
from langgraph.graph import StateGraph, END

class State(TypedDict, total=False):
    step:int; window:tuple; result:dict; verdict:object; trace:list

def observe(s): return {"step":0,"trace":[]}
def plan(s):    return {"window":MENU[min(s["step"],len(MENU)-1)]}
def act(s):     return {"result":REGISTRY["fit_diphoton"](masses,window=s["window"])}  # node calls the skill
def judge_n(s): return {"verdict":judge(s["result"])}
def route(s):
    if s["verdict"].passed or s["step"]>=len(MENU)-1: return "done"
    return "improve"
def improve(s):
    return {"step":s["step"]+1,
            "trace":s["trace"]+[f"step {s['step']}: win={s['window']} "
                    f"mass={s['result']['mass']} {s['verdict'].detail}"]}

g=StateGraph(State)
for n,f in [("observe",observe),("plan",plan),("act",act),("judge",judge_n),("improve",improve)]:
    g.add_node(n,f)
g.set_entry_point("observe")
g.add_edge("observe","plan"); g.add_edge("plan","act"); g.add_edge("act","judge")
g.add_conditional_edges("judge",route,{"improve":"improve","done":END})
g.add_edge("improve","plan")
out=g.compile().invoke({})
for line in out["trace"]: print(line)
print("FINAL:", out["result"], "->", out["verdict"].detail)

fig,ax=plt.subplots(figsize=(9,3.2))
trace=[float(l.split("mass=")[1].split()[0]) for l in out["trace"]]
for i,m in enumerate(trace):
    v=judge({"mass":m}); c="#31a354" if v.passed else "#d62728"
    ax.scatter([m],[i],s=180,c=c,zorder=3); ax.text(m,i+0.15,f"{m}",ha="center",fontsize=8,color=c)
ax.axvline(M_H_TRUE,c="k",ls="--"); ax.set_yticks(range(len(trace)))
ax.set_yticklabels([f"step {i}" for i in range(len(trace))]); ax.set_xlim(122,126)
ax.set_title("the spine routes on the ORACLE, not the self-grade -> walks to PASS")
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); plt.tight_layout(); plt.show()
```

### Skill vs agent vs langgraph — the difference, in one table

These three get blurred constantly. They are three different things, and we just built all three *around the same `fit_diphoton` skill*:

| | **skill** (stage 1) | **agent** (stage 2) | **langgraph** (stage 4) |
|---|---|---|---|
| what it is | one named, versioned **tool** with a schema | a **loop** that calls tools, with memory | that loop as an **explicit graph** |
| who decides | nobody — you call it | a **planner** picks the next tool | the **graph's edges** route it |
| state | none | `memory.json` between runs | a typed `State` flowing through nodes |
| control flow | n/a | hidden in Python `for`/`if` | **visible nodes + edges** |
| when it stops | after one call | when its own score says so | when a **routed edge** says so |
| analogy | a power drill | a worker using drills | the factory floor plan |

One sentence each: a **skill** is *what* you can do; an **agent** is *who* decides to do it and remembers; a **langgraph** is *where* that decision process lives, drawn out so you can inspect and gate it.

## 6 · The IMPROVEMENT LOOP — critique, revise, re-render

Everything above grows *organs*. This is the other half of the deck's thesis: an agent that gets **better without the model changing**, by critiquing its own output against a measurable signal and revising.

We give it a deliberately *bad* starting fit (window too wide, sigma too loose) and a loop that **hill-climbs against the judge**:

`propose a tighter window -> rescore -> KEEP it only if the judge score improves, else REVERT`, repeat until the judge passes or the budget runs out. The score and the keep/revert rule are **deterministic code** (the spine), not vibes — exactly the `--auto` autoresearch lesson from Lab 2: a fixed objective, a memory of the best-so-far, and a stop rule the actor can't bribe. Crucially the loop only *sees* the score, never `truth.json`.

```python
def score(state):
    """the SPINE's objective: how far the fit is from truth (lower is better).
    The agent sees this NUMBER; it never opens truth.json itself."""
    return judge({"mass":state["mass"]}).score

def measure(window, sigma=2.0):
    r=fit(masses, window=tuple(window), sigma=sigma)
    return {"window":tuple(window),"sigma":sigma,
            "mass":r["mass"],"significance":r["significance"]}

rng=random.Random(7)                        # deterministic walk
def propose(state):
    """the BRAIN's move: ONE random local move -- nudge the window centre by up
    to +-6 GeV and rescale its width. A stochastic hill-climb: it wanders until
    it happens to find the bump, then tightens onto it. Many iterations by design."""
    lo,hi=state["window"]; c=(lo+hi)/2.0; w=hi-lo
    c2=min(174.0,max(106.0,c+rng.uniform(-6,6)))
    w2=min(40.0,max(5.0,w*rng.uniform(0.7,1.1)))
    return measure((max(100.0,c2-w2/2), min(180.0,c2+w2/2)))

state=measure((150.0,170.0))                # BLIND start: a background-only window
trace=[dict(state)]; best=score(state); nkeep=0
print(f"iter 0 (start, blind -- agent doesn't know where the bump is): "
      f"window=({state['window'][0]:.1f},{state['window'][1]:.1f}) "
      f"mass={state['mass']} score={best:.2f} -> {judge({'mass':state['mass']}).detail}")
for it in range(1,41):
    cand=propose(state)                     # one random local move
    if score(cand) < best:                  # KEEP only if the judge score improves
        state=cand; best=score(cand); action="KEEP"; nkeep+=1
    else:
        action="revert"
    trace.append(dict(state))
    print(f"iter {it:2d}: window=({state['window'][0]:.1f},{state['window'][1]:.1f}) "
          f"mass={state['mass']:6.2f} score={best:6.2f}  [{action}]")
    if judge({"mass":state["mass"]}).passed:
        print(f"iter {it}: JUDGE PASSES -> CONVERGED after {it} iterations "
              f"({nkeep} moves kept)"); break

fig,ax=plt.subplots(figsize=(9,3.6))
xs=[t["mass"] for t in trace]
ax.plot(range(len(xs)),xs,"o-",c="#6a51a3",ms=3)
ax.axhline(M_H_TRUE,c="k",ls="--"); ax.axhspan(124,126,color="#31a354",alpha=.15)
ax.text(0,125.4,"PASS band (125+-1)",color="#31a354",fontsize=9)
ax.set_xlabel("iteration"); ax.set_ylabel("fitted mass [GeV]")
ax.set_title(f"stochastic hill-climb: wanders, finds the bump, tightens -> PASS ({len(xs)-1} iters)")
plt.tight_layout(); plt.show()
```

### ▶ Press the button — *feel* the search

The table above is the record; this is the **live organism**. Drag the slider to scrub through the search: the shaded band is the agent's current fit window, the red line is its fitted mass, the dashed line is the hidden truth. Watch it wander through the background, *find* the bump, then tighten onto it. Hit **▶ RUN** to animate the whole hill-climb on its own.

*(This is the slide-82 widget made real: one number — the judge score — driving every move, with the truth never shown to the agent.)*

```python
try:
    from ipywidgets import IntSlider, Button, Output, HBox, Layout
    HAVE_W = True
except Exception:
    HAVE_W = False
    print("ipywidgets not available (fine outside Colab) -- showing a static frame instead.")

def draw_frame(it):
    st=trace[it]; v=judge({"mass":st["mass"]})
    col="#2ca02c" if v.passed else "#d62728"
    fig,axs=plt.subplots(1,2,figsize=(11,3.6))
    a=axs[0]
    a.hist(masses,bins=80,range=(100,180),color="#c6dbef",edgecolor="white")
    lo,hi=st["window"]; a.axvspan(lo,hi,color="#6a51a3",alpha=.18)
    a.axvline(st["mass"],c=col,lw=2.2)
    a.axvline(M_H_TRUE,c="k",ls="--",lw=1.2)
    a.set_xlim(100,180); a.set_title(f"iter {it}: window=({lo:.0f},{hi:.0f})  "
                                     f"mass={st['mass']:.2f}  score={v.score:.2f}  "
                                     f"{'PASS' if v.passed else 'FAIL'}", color=col)
    a.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]")
    b=axs[1]
    ms=[t["mass"] for t in trace]
    b.plot(range(len(ms)),ms,"-",c="#bbbbbb",lw=1)
    b.plot(range(it+1),ms[:it+1],"-o",c="#6a51a3",ms=4)
    b.scatter([it],[st["mass"]],s=120,c=col,zorder=5)
    b.axhline(M_H_TRUE,c="k",ls="--"); b.axhspan(124,126,color="#2ca02c",alpha=.15)
    b.set_xlim(0,len(trace)-1); b.set_xlabel("iteration"); b.set_ylabel("fitted mass")
    b.set_title("the climb so far (green band = PASS)")
    plt.tight_layout(); plt.show()

if HAVE_W:
    slider=IntSlider(value=0,min=0,max=len(trace)-1,step=1,description="iter:",
                     continuous_update=True,layout=Layout(width="420px"))
    run=Button(description="\u25b6 RUN the search",button_style="success",
               icon="play")
    out=Output()
    def on_iter(i):
        with out: out.clear_output(wait=True); draw_frame(i["new"])
    slider.observe(on_iter,"value")
    def on_run(b):
        import time
        for i in range(len(trace)):
            slider.value=i; time.sleep(0.28)
    run.on_click(on_run)
    with out: draw_frame(0)
    display(HBox([slider,run],layout=Layout(align_items="center")))
    display(out)
else:
    draw_frame(len(trace)-1)
```

## 7 · How physicists *actually* discover something

Everything above grew *organs*. This is the other lens: the same steps are what a real Higgs analysis does. The lab is not a metaphor bolted on — the `judge()` really is the five-sigma gate, and `truth.json` really is the blind analysis. (Verified against CERN's own write-up of the 2012 discovery.)

**The actual process, step by step:**

1. **You can't see the particle — you see its debris.** The Higgs lives ~10⁻²² s, so it decays before it reaches any detector. Physicists reconstruct it from its decay products — here, two photons → the invariant mass `m_γγ`.
2. **Needle in a haystack.** The Higgs appears in about **1 in a billion** collisions, and its decay products look exactly like ordinary background. You cannot tell *which* event is signal — only that signal is *in the sample*.
3. **The bump hunt.** Plot the invariant mass. Background is a smooth falling curve; signal adds a small **bump** at the particle's mass. (CERN's analogy: a die that's *sometimes* loaded to land on 3 — you can't catch the cheat, but enough rolls reveal the bias.)
4. **Look-elsewhere + systematics.** A bump somewhere is expected by chance; physicists correct for *where* they looked, and must explain every systematic (detector calibration, background shape) before claiming anything.
5. **Five sigma.** A discovery is declared when the chance that the bump is a fluctuation is ~**1 in 3.5 million** — 5 standard deviations. ATLAS and CMS crossed it on **4 July 2012**.
6. **Then prove it's *the* Higgs.** A bump is a *new particle*; identifying it means measuring its **spin (must be 0)** and its couplings. That took 2.5× more data, settled by **March 2013**.

**And the discipline that makes it trustworthy:** *blinding*. The analysis is developed with the signal region hidden, so nobody tunes cuts toward the answer. Our `truth.json` — readable **only** by `judge()` — is exactly that blinding, enforced in code.

### The organ ladder *is* the physicist's method

| organism | the physics act it instantiates |
|---|---|
| **vibe blob** | "there's a bump!" — no background model, no statistics. A false peak; this is how discoveries get *retracted*. |
| **skill** | the **fit**: signal (Gaussian) on background (smooth) — the bump-hunt tool itself. |
| **agent** | **scan the mass window / tune cuts**, keep the best — but self-grading on *significance* is the trap physicists avoid: significance and accuracy are different objectives (the Lab-2 lesson). |
| **harness** | the **five-sigma gate** — a judge the analyst cannot bribe. The whole point of the `judge()`. |
| **langgraph** | the **analysis pipeline**: fixed control flow, the blind-judge gate decides when you may say "done". |
| **improvement loop** | **cut optimisation / blinding**: tune against a fixed objective you can't game, then unblind once. |

So the deck's thesis — *certainty lives in code, judgment lives in the brain* — is just the physicist's rule: **the verifier must be something the person wanting the discovery cannot edit.**

```python
# the five-sigma gate, made concrete: local excess vs a fluctuation
import math
def local_significance(s, b):
    """crude Gaussian significance of s events on top of b expected background."""
    return s/math.sqrt(b) if b>0 else 0.0

# our toy: ~600 signal under the bump, background under the +-2sigma core ~ small
core_sig = sum(1 for m,l in zip(masses,labels) if l=="sig" and abs(m-M_H_TRUE)<=4)
core_bkg = sum(1 for m,l in zip(masses,labels) if l=="bkg" and abs(m-M_H_TRUE)<=4)
z = local_significance(core_sig, core_bkg)
print(f"toy bump: {core_sig} signal over {core_bkg} background -> local ~{z:.0f} sigma")
print("(our toy is signal-rich on purpose; the real Higgs was ~1-in-a-billion,")
print(" which is why it needed 5 sigma and years of LHC data to stand up.)")

fig,ax=plt.subplots(figsize=(9,3.6))
ax.hist(masses,bins=80,range=(100,180),color="#c6dbef",edgecolor="white",label="data")
b=np.linspace(100,180,300)
ax.plot(b, 9000*np.exp(-(b-100)/20.0), c="#1f77b4", lw=2, label="background model")
ax.plot(b, 9000*np.exp(-(b-100)/20.0)+core_sig*np.exp(-0.5*((b-M_H_TRUE)/2)**2)/(2*math.sqrt(2*math.pi)),
        c="#d62728", lw=2, label="background + signal")
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); ax.set_ylabel("events")
ax.set_title("the bump hunt: data, fitted background, and the excess that is the discovery")
ax.legend(); plt.tight_layout(); plt.show()
```

## 8 · Data vs the SM prediction — and the bump significance

This is the picture the discovery *actually* lives in, and the one the organ ladder was dancing around. A real analysis never compares data to a hidden truth number — it compares **data to a Standard-Model prediction** (a background-only Monte Carlo) and reads the excess off the difference.

- **SM diphoton MC (prediction):** the smooth falling continuum, *no Higgs*. This is the null hypothesis — what we'd see if there were no new particle.
- **Data:** the same continuum **plus** a bump at 125 GeV.
- **The excess** (data − prediction) is the signal. That's the discovery.

Run it: the lower panel is the **pull** `(data − MC)/√MC` — flat noise everywhere except a tall spike at the Higgs mass.

```python
import numpy as np
def hist_counts(xs, edges):
    h,_ = np.histogram(xs, bins=edges); return h.astype(float)

edges = np.arange(100, 180.01, 2.0)
data_h = hist_counts(masses, edges)
mc_h   = hist_counts(mc_bkg, edges)
mc_h  *= len(masses)/len(mc_bkg)          # normalise MC to the data size
ctr    = 0.5*(edges[1:]+edges[:-1])

fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True,
                     gridspec_kw={"height_ratios":[2.2,1]})
a=axs[0]
a.errorbar(ctr,data_h,yerr=np.sqrt(data_h),fmt="o",ms=3,c="k",lw=1,label="data")
a.plot(ctr,mc_h,"-",c="#1f77b4",lw=2,label="SM diphoton MC (prediction)")
a.set_ylabel("events / 2 GeV"); a.legend()
a.set_title("Data vs SM prediction: the SM has NO bump -- the excess at 125 is the Higgs")
b=axs[1]
pull=(data_h-mc_h)/np.sqrt(np.maximum(mc_h,1))
b.bar(ctr,pull,width=1.8,color=["#d62728" if abs(p)>5 else "#999999" for p in pull])
b.axhline(0,c="k",lw=.8); b.axhline(5,c="#2ca02c",ls="--"); b.axhline(-5,c="#2ca02c",ls="--")
b.set_ylabel(r"pull $(D-M)/\sqrt{{M}}$"); b.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]")
b.set_title("the pull: flat noise, except a spike at the Higgs")
plt.tight_layout(); plt.show()
```

### The bump significance — the number that *is* the discovery

Physicists don't eyeball the spike; they fit signal+background over the window and report the **local significance** of the signal strength. We use the profile-likelihood / asymptotic formula (Cowan et al. 2011) — the same one the LHC experiments use — on the data and the fitted background:

$$Z=\sqrt{2\,\big[(s+b)\ln\!\tfrac{(s+b)(b+\sigma^2)}{b^2+(s+b)\sigma^2}-\tfrac{b^2}{\sigma^2}\ln\!\big(1+\tfrac{\sigma^2 s}{b(b+\sigma^2)}\big)\big]}$$

with `σ` the background uncertainty. `Z ≥ 5` is a discovery. Watch the verdict flip from a *fluctuation* to a *discovery* purely by how much data you collect — that is why the real Higgs needed years of LHC collisions.

```python
import math
def ams(s, b):
    """profile-likelihood local significance for a counting experiment with a
    known background (Cowan et al. 2011, eq. 70): Z = sqrt(2[(s+b)ln(1+s/b)-s])."""
    if s<=0 or b<=0: return 0.0
    return math.sqrt(max(2.0*((s+b)*math.log(1.0+s/b)-s), 0.0))

# normalise the SM MC to the DATA in a SIDEBAND (away from the bump) -- exactly
# what a real analysis does: fit the background shape where there is no signal,
# then predict how much background should leak under the peak.
side_data = sum(1 for m in masses if (100<=m<115) or (135<=m<=180))
side_mc   = sum(1 for m in mc_bkg if (100<=m<115) or (135<=m<=180))
NORM = side_data/side_mc

def bump_significance(mu=M_H_TRUE, sig=2.0, scale=1.0):
    lo,hi=mu-3*sig,mu+3*sig
    n_obs=sum(1 for m in masses if lo<=m<hi)*scale
    b=sum(1 for m in mc_bkg if lo<=m<hi)*NORM*scale
    s=max(n_obs-b, 0.0)
    return s, b, ams(s, b)

for scale in (0.02, 0.05, 0.1, 0.4):
    s,b,z=bump_significance(scale=scale)
    verdict="FLUCTUATION" if z<3 else ("EVIDENCE (3-5 sigma)" if z<5 else "DISCOVERY (>=5 sigma)")
    print(f"luminosity x{scale:>4}:  s={s:7.1f}  b={b:7.1f}  Z={z:5.1f} sigma  -> {verdict}")

s,b,z=bump_significance()
fig,ax=plt.subplots(figsize=(9,3.6))
m=np.linspace(115,135,200)
bg=sum(1 for x in mc_bkg if 115<=x<135)*NORM/20.0      # bkg density per 0.1 GeV
ax.plot(m, bg*np.ones_like(m), c="#1f77b4", lw=2, label="SM prediction (b)")
ax.fill_between(m, bg, bg+s*np.exp(-0.5*((m-M_H_TRUE)/2)**2)/(2*math.sqrt(2*math.pi))*0.3,
                color="#d62728", alpha=.5, label="signal excess (s)")
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); ax.set_ylabel("events / 0.1 GeV")
ax.set_title(f"bump significance: s={s:.0f} over b={b:.0f}  ->  Z={z:.1f} sigma  "
             f"({'DISCOVERY' if z>=5 else 'not yet'})")
ax.legend(); plt.tight_layout(); plt.show()
```

**Why this matters for the lab.** The `judge()` of section 4 checked a mass against `truth.json`. A real judge does the above: it fits the **excess over the SM prediction** and asks *is Z ≥ 5?* The hidden truth is replaced by a **prediction you can compute and a statistic you cannot argue with** — which is exactly what makes the verifier unbribeable.

## Takeaways

- **vibe** can't tell 102 from 125 — no organs.
- **skill** = a reusable, versioned capability (stop rewriting the fit).
- **agent** = loop+memory+reflex, but *self-grading optimizes the wrong objective* (significance, not accuracy).
- **harness** = a judge the author can't bribe; `truth.json` is read by the judge **only**, turning 'done' into a fact about the world.
- **langgraph** = the loop as an inspectable, routed spine; certainty lives in code, judgment lives in the brain.
- **improvement loop** = critique (spine) + revise + a stop rule the actor can't edit → the code gets better while the model stays fixed.

### One table: the organism *is* the physicist's method

| organism | the physics act it instantiates |
|---|---|
| **vibe blob** | "there's a bump!" — no background model, no statistics. A false peak; this is how discoveries get *retracted*. |
| **skill** | the **fit**: signal (Gaussian) on background (smooth) — the bump-hunt tool itself. |
| **agent** | **scan the mass window / tune cuts**, keep the best — but self-grading on *significance* is the trap physicists avoid: significance and accuracy are different objectives. |
| **harness** | the **five-sigma gate** — a judge the analyst cannot bribe. |
| **langgraph** | the **analysis pipeline**: fixed control flow, the blind-judge gate decides when you may say "done". |
| **improvement loop** | **cut optimisation / blinding**: tune against a fixed objective you can't game, then unblind once. |

Same thesis as the deck, on the data that found the Higgs: **the verifier must be something the person wanting the discovery cannot edit.**


==============================================================================
# LAB 4 · Discovery WITHOUT truth (no god's-eye injection)
==============================================================================

Self-contained source of both notebooks, flattened to plain text for an
LLM to read or re-create. Markdown cells are prose; ```python blocks are
runnable code, in execution order.

# Lab 4 · Discovery **without truth**

Lab 3 cheated: `truth.json` held `M_H = 125` and the judge compared against it -- a god's-eye truth we injected, so the judge was unbribeable only because we **rigged the universe**. Real physicists have no such file. They never verify against *truth*; they verify against things **independent of the person wanting the result**.

This lab removes the injection. The agent is never told the mass and gets no number to aim at. The verifier is the only thing physics can actually use:

1. a **control region** -- a sideband where you *expect* nothing; if your method 'discovers' there, your method is broken;
2. a **second, independent detector** -- different resolution, different noise; a bump that appears in *both* is not one detector's artifact;
3. a **5-sigma gate** on the excess over a fitted background prediction.

Truth exists in the simulator. **No code reads it.** Run all.

## 1 · The data -- truth exists, but is read by no one

Two detectors see the *same* physics with *different* eyes: detector A has resolution 2 GeV, detector B has resolution 3.5 GeV and its own noise seed. A control band (150-170 GeV) is pure background -- there is no Higgs there. The hidden mass is written to `truth.json` and **only the final unblinding peeks**, after the verdict is already locked.

```python
import csv, math, random, json
import numpy as np
import matplotlib.pyplot as plt

M_H_TRUE, SIG = 125.0, 2.0          # hidden truth -- NO analysis code reads this
M_LO, M_HI = 100.0, 180.0
N_BKG, N_SIG = 8000, 600
CTRL = (150.0, 170.0)               # control band: must be flat (no signal)

def _bkg(rng):
    tau=20.0; a,b=M_LO/tau,M_HI/tau; u=rng.random()
    return -tau*math.log(math.exp(-a)*(1.0-u*(1.0-math.exp(-(b-a)))))

def make(seed, res):
    rng=random.Random(seed)
    bkg=[_bkg(rng) for _ in range(N_BKG)]
    sig=[rng.gauss(M_H_TRUE,res) for _ in range(N_SIG)]
    return bkg+sig

detA = make(1, 2.0)                 # detector A: resolution 2 GeV
detB = make(99, 3.5)                # detector B: independent noise, worse eyes

json.dump({"M_H_TRUE":M_H_TRUE}, open("truth.json","w"))   # sealed until unblinding
print("detector A:", len(detA), "events;  detector B:", len(detB), "events")
print("control band (expect NOTHING):", CTRL)
print("truth.json exists but the analysis below never opens it.")

fig,ax=plt.subplots(figsize=(8,3.6))
ax.hist(detA,bins=80,range=(100,180),histtype="step",lw=2,color="#1f77b4",label="detector A")
ax.hist(detB,bins=80,range=(100,180),histtype="step",lw=2,color="#e6550d",label="detector B")
ax.axvspan(*CTRL,color="#999999",alpha=.2); ax.text(160,ax.get_ylim()[1]*.85,"control",fontsize=9)
ax.set_xlabel("$m_{\gamma\gamma}$ [GeV]"); ax.set_ylabel("events")
ax.set_title("two independent detectors + a control band (no truth shown)")
ax.legend(); plt.tight_layout(); plt.show()
```

## 2 · The measurement -- fit a bump, report a mass (no truth available)

The agent's only job: scan the spectrum for an excess over a smooth background and report the mass of the largest one. It has **no target** -- nothing to aim at, nothing to overfit to. It just looks for the biggest bump.

```python
def counts(xs, edges):
    h,_=np.histogram(xs,bins=edges); return h.astype(float)

def fit_background(xs, edges):
    """Fit a smooth falling background using ONLY the sidebands (m<115, m>135),
    i.e. never touching the signal region -- the real bump-hunt discipline."""
    ctr=0.5*(edges[1:]+edges[:-1])
    h=counts(xs,edges)
    side=(ctr<115)|(ctr>135)
    # log-linear fit of the falling continuum on the sidebands
    A=np.vstack([np.ones(side.sum()), ctr[side]]).T
    coef,*_=np.linalg.lstsq(A, np.log(np.maximum(h[side],1.0)), rcond=None)
    return np.exp(coef[0]+coef[1]*ctr)          # predicted background per bin

def find_bump(xs):
    """bump hunt: excess of data over the sideband-fitted background.
    No truth, no target -- just 'where does the data rise above the prediction?'."""
    edges=np.arange(M_LO,M_HI+0.01,2.0)
    h=counts(xs,edges); ctr=0.5*(edges[1:]+edges[:-1])
    bg=fit_background(xs,edges)
    excess=h-bg
    i=int(np.argmax(excess))
    return ctr[i], excess[i]

mA,_=find_bump(detA); mB,_=find_bump(detB)
print(f"detector A reports a bump at {mA:.1f} GeV")
print(f"detector B reports a bump at {mB:.1f} GeV")
print("(the agent has NO idea the truth is 125 -- it just found the biggest excess)")
```

## 3 · The verifier -- three checks, **none of which is truth**

This is the whole point. The judge does not know 125 and does not care. It asks three questions whose answers are *independent of anyone's wish*:

- **control:** is the control band flat? (if a 'bump' shows up there, the method is broken -- reject everything)
- **consistency:** do two independent detectors agree on the mass?
- **significance:** is the excess over the fitted background ≥ 5σ?

```python
def z_excess(xs, mu, half=6.0):
    """profile-likelihood Z of the excess over the sideband-fitted background."""
    edges=np.arange(M_LO,M_HI+0.01,2.0)
    h=counts(xs,edges); ctr=0.5*(edges[1:]+edges[:-1])
    bg=fit_background(xs,edges)
    sel=(ctr>=mu-half)&(ctr<=mu+half)
    s=max((h[sel]-bg[sel]).sum(),0.0); b=bg[sel].sum()
    if s<=0 or b<=0: return 0.0
    return math.sqrt(max(2.0*((s+b)*math.log(1.0+s/b)-s),0.0))

def control_is_flat(xs):
    zc=z_excess(xs, mu=sum(CTRL)/2, half=(CTRL[1]-CTRL[0])/2)
    return zc, zc < 3.0          # <3 sigma in the control band = method is sane

def verifier(massA, massB, detA, detB):
    zc, ok_ctrl = control_is_flat(detA)
    consistent = abs(massA-massB) <= 3.0          # two detectors agree
    zA = z_excess(detA, massA); zB = z_excess(detB, massB)
    discovered = ok_ctrl and consistent and zA>=5 and zB>=5
    print(f"  control band:      Z={zc:4.1f}  -> {'FLAT (method sane)' if ok_ctrl else 'BUMP?! method broken'}")
    print(f"  two-detector agree: |{massA:.1f}-{massB:.1f}|={abs(massA-massB):.1f} -> {'AGREE' if consistent else 'DISAGREE'}")
    print(f"  significance:       A Z={zA:4.1f}  B Z={zB:4.1f}  -> {'>=5' if zA>=5 and zB>=5 else '<5'}")
    print("  VERDICT:", "DISCOVERY" if discovered else "no claim")
    return discovered

print("VERIFIER (holds no truth):")
verdict = verifier(mA, mB, detA, detB)
```

## 4 · Unblinding -- *only now* do we peek

The verdict is locked. **Only after** the claim is fixed do we open `truth.json` -- not to decide, but to *grade the method*. This is the real order of operations: the verifier never used the truth; the truth only tells *us*, after the fact, whether the independent checks happened to be right.

```python
true = json.load(open("truth.json"))["M_H_TRUE"]   # peek AFTER the verdict
print(f"verdict was: {'DISCOVERY' if verdict else 'no claim'}")
print(f"detectors said {mA:.1f} / {mB:.1f} GeV;  hidden truth was {true:.1f} GeV")
print(f"the independent checks pointed at {abs((mA+mB)/2-true):.1f} GeV from truth "
      f"-- WITHOUT ever seeing it.")
```

## 5 · The cheat, exposed -- what the control region is *for*

Now run the **same** verifier on a detector that has *no* Higgs -- pure background. A method that claims a discovery here is broken, and the control region catches it. This is how physicists know their verifier is honest: not by trusting it, but by **trying to fool it** and watching it refuse.

```python
rng=random.Random(7)
detNULL=[_bkg(rng) for _ in range(N_BKG)]        # NO signal at all
mN,_=find_bump(detNULL)
print("a HIGGS-FREE detector; the biggest fluctuation is at", f"{mN:.1f} GeV")
print("VERIFIER on null data (must say 'no claim'):")
_ = verifier(mN, mN, detNULL, detNULL)
print("\nIf it had said DISCOVERY, we would NOT trust the real result either.")
```

## Takeaways

- A verifier is **not** a truth oracle. It is the strongest adversary you can build that the person being verified **cannot edit**.
- Physics buys independence structurally: **control regions** (catch a broken method), **a second detector** (catch one team's artifact), **a 5σ statistic** (reproducible by anyone), **blinding** (remove the temptation).
- `truth.json` in Lab 3 was a *rigged universe*. Here it exists but is read by no analysis code -- only the post-hoc unblinding peeks, to grade the method, never to make the claim.
- The agent got *no target*. It found the bump because the bump is real, and the verifier approved because the evidence is independent -- not because anything compared to 125.

Same rule as always, now honest: **the verifier must be something the person wanting the discovery cannot move.**
