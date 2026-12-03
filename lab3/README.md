# Lab 3 · H → γγ — one progression: vibe → skill → agent → harness → langgraph

The Raymundus Llullus ladder, run on a dummy physics analysis: **find a 125 GeV
boson in a diphoton mass spectrum** (Gaussian signal on a falling background).
Same data, five organisms. Each stage adds exactly one organ, and the diff is
the lesson.

```
stage0_vibe.py     AMOEBA   bin the histogram, point at the tallest bin        -> 102 GeV (wrong, no idea)
skills/fit_diphoton  SKILL   a named, versioned, typed measurement organ       -> 122.8 GeV
stage2_agent.py    AGENT    loop + memory + reflex, grades ITSELF             -> locks 123.05 (self-grade is wrong objective)
harness.py         HARNESS  unbribeable oracle judge-of-done (reads truth.json)-> exposes 123.05 = FAIL
stage4_graph.py    LANGGRAPH routed loop: brain proposes, SPINE (judge) decides-> iterates to 124.15 = PASS
```

## Run it

```bash
cd lab3
python3 -m pip install -q langgraph   # only stage 4 needs it
python3 diphoton_data.py     # write diphoton.csv + truth.json (seed 42)
python3 stage0_vibe.py       # the blob
python3 skills/fit_diphoton.py
rm -f memory.json; for i in 1 2 3 4 5 6; do python3 stage2_agent.py; done
python3 -c "import harness; print(harness.judge({'mass':123.05}))"
python3 stage4_graph.py      # the spine routes to PASS
```

## The one-line lesson per organ

| Organ | What it adds | What breaks without it |
|-------|--------------|------------------------|
| **vibe** | none — one blob reacts | can't tell 102 from 125 |
| **skill** | reusable, versioned capability | every agent rewrites the fit from scratch |
| **agent** | loop + memory + reflex | grades itself on significance → optimizes the wrong thing |
| **harness** | a judge the author can't bribe | "done" is the agent's opinion, not a fact |
| **langgraph** | the loop as an inspectable, routed spine | control flow lives in vibes, not in code |

## Why langgraph, specifically (rationale)

The agent (stage 2) already loops. The graph is not a new *capability*, it is a
new *guarantee*: it moves the **done-decision out of the brain and into an
edge**. `route()` is deterministic code; `judge()` is the unbribeable oracle; the
conditional edge `judge -> {improve | END}` is the spinal cord. The model
proposes a mass, the spine decides whether the world agrees. That is the whole
cephalization thesis of the deck, in ten lines of graph.

## Honesty box

- `truth.json` (M_H = 125.0) is read **only** by `harness.judge`. The fit code
  never imports it — same rule as the lab's `A_TRUE` and the higgs repo's
  `evals/coding/oracles`.
- The signal/bkg labels are in the CSV (it is a toy); the *mass truth* is not.
- `seed=42` keeps the workshop deterministic; remove it and watch the reflex
  and the spine actually earn their keep.
