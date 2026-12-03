# Live demo — vibe → skill → agent → harness → LangGraph (a closed loop)

A 6-stage live tutorial run **stage by stage in opencode**, one running example:
*find a 125 GeV Higgs in a diphoton mass spectrum.* Each stage prints what it
does and writes a plot to `out/`. The brain is a **stub** (no API key); the last
stage shows the one-line swap to a real LLM. The loop is **optimizeable** — the
graph routes on the unbribeable oracle and iterates until the world agrees.

## Run

```bash
./run.sh            # all six stages
./run.sh 0 1 2 3 4  # one stage per narration beat
PYTHON=/path/to/venv/bin/python ./run.sh   # needs numpy + matplotlib (+ langgraph for stage 4)
```

## The five organs (one added per act)

| Act | Organ | What it adds | What it still can't do | Plot |
|---|---|---|---|---|
| 0 | **vibe** | point at the tallest bin | tell right from wrong | `stage0_vibe.png` |
| 1 | **skill** | a named, versioned, schema'd tool a planner calls by name | verify itself | `stage1_skill.png` |
| 2 | **agent** | OBSERVE→PLAN→ACT→IMPROVE loop + memory + reflex | grades itself on the *wrong* objective | `stage2_agent.png` |
| 3 | **harness** | unbribeable judge reads `truth.json` the fit never sees | (nothing — this is the ground) | `stage3_harness.png` |
| 4 | **LangGraph** | the loop as a state machine; the **oracle decides the edge** | — closed loop | `stage4_graph.png` |
| 5 | **LLM swap** | stub brain → real LLM call; the graph is unchanged | — | (diff only) |

## The story the plots tell

- **Stage 0**: the vibe blob says **102 GeV** — that's the *background* peak, not the bump.
- **Stage 1**: the skill fits **123 GeV** — close, but it can't check itself.
- **Stage 2**: as windows tighten, **accuracy improves but the self-grade (significance) falls** — so the agent keeps the loosest window. Self-grading is the bug.
- **Stage 3**: the harness overturns it — the agent's "best" is a **FAIL**, the discarded window is a **PASS**.
- **Stage 4**: the closed loop iterates `FAIL→FAIL→PASS` and stops at **124.15 GeV** because the *oracle* says so, not a vibe.

## The one idea

> The model proposes, the **harness decides**. The brain can be a stub or GPT;
> the loop is identical. You never let the agent grade its own homework.

## Practice path (typed prompts, later)

Once you can narrate it, drive it with typed prompts per stage — e.g. add a
window to `MENU` and rerun; break the oracle and watch it still catch you; raise
the tolerance and watch the loop stop early. That turns the narration into an
optimizeable loop you operate live.
