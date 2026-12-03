# From a Vibe Blob to a Verifiable Spine: Growing Agent Organs on a Toy H → γγ Analysis

*Raymundus Llullus Lab · companion paper to `lab3/raymundus_lab3_higgs_COLAB.ipynb`*

**U. Pérez** — (a pedagogical study; all data are simulated)

---

## Abstract

We use a single dummy particle-physics problem — recovering a 125 GeV resonance in a
diphoton invariant-mass spectrum (a Gaussian signal on a falling Standard-Model
background) — to make precise three notions that are routinely conflated in agentic
software: the **skill**, the **agent**, and the **workflow graph (LangGraph)**. Starting
from an unstructured "vibe" program that points at the tallest histogram bin (102 GeV,
a background peak), we grow successive *organs* — a versioned callable skill, a
memory-bearing agent loop, an unbribeable oracle judge, and an explicit routed graph —
and finally a self-improving loop that hill-climbs against the judge. We close by
mapping each organ onto the corresponding step of a real Higgs analysis (the bump hunt,
the data-versus-MC comparison, and the five-sigma gate), arguing that the agent-design
rule *"certainty lives in code, judgment lives in the brain"* is the software analogue
of the physicist's rule that *the verifier must be something the person wanting the
discovery cannot edit*. All results are reproducible from one notebook; the code is
stdlib + matplotlib.

---

## 1. Introduction

The dominant way of using a language model on a task is a single undifferentiated
prompt — "vibe coding" — in which one blob of text writes the code, runs it, reads the
error, and rewrites it, with no persistent state and no way to distinguish *done* from
*not done*. This is the correct organism for a one-off task and the wrong one for a
multi-step analysis, for exactly three reasons: it has **no memory**, **no roles**, and
**no state**.

The thesis of this work is that capability in agentic systems is not added by making
the model bigger but by adding **internal organization** — organs — around a fixed
model. We demonstrate this on a problem small enough to hold in one file but real
enough to carry the actual statistical structure of a discovery: a **bump hunt**.

We make three contributions:

1. A **ladder of organisms** (vibe → skill → agent → harness → graph → improvement
   loop) built around one physics fit, where each rung adds exactly one organ and the
   diff between rungs *is* the lesson.
2. A **concrete disambiguation** of skill vs. agent vs. LangGraph, demonstrated by
   running all three around the *same* fit.
3. A **physics mapping**: each organ is the software counterpart of a real step in the
   2012 Higgs analysis, culminating in the bump-significance statistic that turns an
   excess into a claim.

---

## 2. The analysis (the dummy physics)

**Data.** We simulate `N_bkg = 8000` background events from a falling continuum
`∝ exp(−m/20 GeV)` on `m ∈ [100,180] GeV`, and `N_sig = 600` signal events from a
Gaussian at `M_H = 125 GeV` with detector resolution `σ = 2 GeV`. The signal is the
needle; the continuum is the haystack.

**The blind-analysis discipline.** The mass truth `M_H` is written to `truth.json`,
which **only the judge is permitted to open**. The measurement code never sees it. This
is the software form of *blinding*: nobody tunes toward the answer.

![Fig. 1](figures/fig1_spectrum.png)

*Figure 1 — the diphoton spectrum. The red component is the signal; the data (blue)
carry a small excess at 125 GeV on top of a steeply falling background. A naive program
points at the tallest bin, which is the background peak near 100 GeV.*

---

## 3. The ladder of organisms

### 3.1 The vibe blob (amoeba)

One function: bin the histogram, return the tallest bin. It reports **102 GeV** and
says "done". The number is wrong (it is the background peak), and the blob has no organ
that could tell it so. This is the baseline.

### 3.2 The skill — a tool a planner can discover and call

A **skill** is not merely a function: it advertises itself with a *name*, a *version*, a
JSON-schema **contract**, and a docstring a planner can read to decide *when* to call
it. We register `fit_diphoton` (a Gaussian-on-exponential fit) in a tool table and let a
tiny planner *choose it by name* and invoke it. It returns **123.05 GeV** — close, but
with no idea whether it is right.

![Fig. 2](figures/fig2_blob_vs_skill.png)

*Figure 2 — the vibe blob (102 GeV, the background peak) versus the skill (123 GeV)
versus truth (125 GeV). The skill is a real measurement; it simply cannot verify itself.*

### 3.3 The agent — a loop that calls the skill, with memory

An **agent** is a loop around the skills: OBSERVE → PLAN → ACT → IMPROVE, where ACT
means *invoke a registered skill by name*, with `memory.json` carried between runs and a
reflex that reverts a bad move. The agent scans progressively tighter mass windows.

**The trap.** The agent grades *itself* on local significance. Significance is largest
in the loosest window (most events), so the agent locks onto the least-accurate window
and stops — even as the fitted mass keeps improving. Self-grading optimizes the wrong
objective.

![Fig. 3](figures/fig3_agent.png)

*Figure 3 — the agent's accuracy (left) improves every run, but its self-grade,
significance (right), falls. It therefore keeps the wrong (loosest) window. This is why
the verifier must be separate from the actor.*

### 3.4 The harness — the unbribeable judge

The fix is a **separate organ** that scores a candidate against `truth.json`, which the
fit code never opens. Deterministic, no model judgment, the author never judges its own
output. It immediately marks the agent's self-chosen best a **FAIL** and a tighter window
a **PASS**.

### 3.5 The LangGraph — the agent's loop, made explicit

The agent's loop lives in hidden `for`/`if` statements. A **StateGraph** lifts it into a
declared object: each step is a *node*, each transition an *edge*, and the done-decision
becomes a *routed conditional edge*:

```
OBSERVE → PLAN → ACT → JUDGE →(fail) IMPROVE → PLAN
                          └────(pass)────────────────→ END
```

`route()` is deterministic code; `judge()` is the oracle. The brain proposes, the spine
decides — so the graph keeps going until the world agrees, which the self-graded agent
could not.

### 3.6 The improvement loop — hill-climbing against the judge

We start the fit *blind* in a background-only window (mass 155.8 GeV, 30.8 GeV from
truth) and let it propose random local moves, **keeping a move only if the judge score
improves**. It wanders, finds the bump, tightens onto it, and converges:
**151 → 147 → 143 → 138 → 134 → 131 → 127 → 124.95 → PASS**, in 19 iterations (10 moves
kept). The code gets better while the model stays fixed.

![Fig. 5](figures/fig5_loop.png)

*Figure 5 — the improvement loop hill-climbs the fitted mass into the truth band. The
green band is the ±1 GeV PASS region; the agent never reads the truth, only the score.*

---

## 4. Skill vs. agent vs. LangGraph

These three are routinely conflated. We built all three around the *same* skill, which
makes the distinction operational rather than verbal.

| | **skill** | **agent** | **LangGraph** |
|---|---|---|---|
| what it is | one named, versioned **tool** with a schema | a **loop** that calls tools, with memory | that loop as an **explicit graph** |
| who decides | nobody — you call it | a **planner** picks the next tool | the **graph's edges** route it |
| state | none | `memory.json` between runs | a typed `State` flowing through nodes |
| control flow | n/a | hidden in Python `for`/`if` | **visible nodes + edges** |
| when it stops | after one call | when its own score says so | when a **routed edge** says so |
| analogy | a power drill | a worker using drills | the factory floor plan |

One sentence each: a **skill** is *what* you can do; an **agent** is *who* decides to do
it and remembers; a **LangGraph** is *where* that decision process lives, drawn out so
you can inspect and gate it.

---

## 5. The physics lens: this is how a discovery is actually made

The ladder is not a metaphor bolted onto physics; each organ instantiates a real step of
the 2012 Higgs analysis (cf. CERN's account of the discovery).

1. **You cannot see the particle, only its debris.** The Higgs lives ~10⁻²² s and decays
   before reaching any detector; physicists reconstruct it from its decay products — here
   two photons → the invariant mass `m_γγ`.
2. **Needle in a haystack.** The Higgs appears in roughly **1 in 10⁹** collisions, and its
   decay products look like ordinary background; one cannot tell *which* event is signal,
   only that signal is *in the sample*.
3. **The bump hunt.** Plot the invariant mass; background is smooth, signal adds a small
   **bump** at the particle's mass.
4. **Look-elsewhere + systematics.** A bump somewhere is expected by chance; one corrects
   for *where* one looked and explains every systematic before claiming anything.
5. **Five sigma.** A discovery is declared when the chance the bump is a fluctuation is
   ~**1 in 3.5 million** (5σ). ATLAS and CMS crossed it on **4 July 2012**.
6. **Then prove it is *the* Higgs.** A bump is a *new particle*; identification requires
   measuring its **spin (must be 0)** and couplings — settled by **March 2013**.

**Data versus the SM prediction.** A real analysis never compares data to a hidden truth
number; it compares **data to a Standard-Model prediction** (a background-only Monte
Carlo, here 2×10⁶ events, normalised to the data in a sideband away from the bump) and
reads the excess off the difference. The lower panel of Fig. 4 is the **pull**
`(D−M)/√M`: flat noise everywhere except a spike at 125 GeV.

![Fig. 4](figures/fig4_data_vs_mc.png)

*Figure 4 — data versus the SM diphoton prediction (top) and the pull (bottom). The SM
has no bump; the excess at 125 GeV is the signal.*

**The bump significance.** We fit signal `s` over the background prediction `b` in the
±3σ window and report the profile-likelihood local significance (Cowan et al., 2011,
eq. 70):

$$Z=\sqrt{2\left[(s+b)\ln\!\left(1+\frac{s}{b}\right)-s\right]}$$

Sweeping the effective luminosity shows the verdict flip from a *fluctuation* to a
*discovery* purely with collected data — the reason the real Higgs needed years of LHC
collisions:

| effective luminosity | s | b | Z | verdict |
|---|---|---|---|---|
| ×0.02 | 13.8 | 28.0 | 2.4σ | fluctuation |
| ×0.05 | 34.6 | 70.0 | 3.8σ | evidence |
| ×0.10 | 69.2 | 140.0 | 5.4σ | **discovery** |
| ×0.40 | 276.7 | 560.1 | 10.9σ | discovery |

**The mapping.**

| organism | the physics act it instantiates |
|---|---|
| **vibe blob** | "there's a bump!" — no background model, no statistics; how discoveries get *retracted* |
| **skill** | the **fit**: signal on background — the bump-hunt tool |
| **agent** | **scan the window / tune cuts**, keep the best — but self-grading on *significance* is the trap (significance ≠ accuracy) |
| **harness** | the **five-sigma gate** — a judge the analyst cannot bribe |
| **LangGraph** | the **analysis pipeline**: fixed control flow, the blind-judge gate decides "done" |
| **improvement loop** | **cut optimisation / blinding**: tune against a fixed objective you cannot game, then unblind once |

---

## 6. Discussion

The through-line is a single rule. In the agent: **certainty lives in code, judgment
lives in the brain** — the model proposes, a deterministic spine (router, budget, judge)
decides. In physics: **the verifier must be something the person wanting the discovery
cannot edit** — hence blinding, hence the five-sigma gate, hence independent
cross-checks (ATLAS *and* CMS). The two rules are the same rule. The organs we grew —
skill, agent, harness, graph, loop — are each a way of moving one more decision out of
the place where it can be wished into existence and into code that cannot be argued with.

**Limitations.** The study is pedagogical. The simulated signal is signal-rich
(S/B ≈ 10%) relative to the real Higgs (~10⁻⁹), so the absolute significances are
inflated; the *mechanism* (data − prediction → Z → 5σ gate) is faithful, the magnitudes
are not. The "learning" in the agent and the loop is scripted calibration and a
stochastic hill-climb, not retraining — which is the point: **memory + loop + verifier =
improvement, with the model held fixed.**

---

## 7. Reproducibility

All figures and tables are produced by a single Colab-ready notebook:
`lab3/raymundus_lab3_higgs_COLAB.ipynb` (stdlib + matplotlib; only the LangGraph cell
needs `pip install langgraph`). The data generator writes `diphoton.csv` (data) and
`truth.json` (the blind truth, read only by the judge). Run all cells top-to-bottom.

## References

1. ATLAS Collaboration, *Observation of a new particle…*, Phys. Lett. B 716 (2012).
2. CMS Collaboration, *Observation of a new boson at 125 GeV*, Phys. Lett. B 716 (2012).
3. A. Cowan, K. Cranmer, E. Gross, O. Vitells, *Asymptotic formulae for likelihood-based
   tests of new physics*, Eur. Phys. J. C 71 (2011) — eq. 70.
4. CERN, *How did we discover the Higgs boson?* / *What does five sigma mean?*
   (home.cern/science/physics/higgs-boson).
5. Cowan et al. background/blinding methodology; Li–Ma significance for counting experiments.
