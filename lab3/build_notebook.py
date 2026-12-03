"""
build_notebook.py — assemble the 5-stage progression into ONE executed notebook.

Builds an .ipynb (markdown rationale + code cells), executes it top-to-bottom
with a real Jupyter kernel, and writes raymundus_lab3_higgs.ipynb with all
outputs captured. Run with the repo venv so langgraph is importable:

    ../higgs/.venv/bin/python build_notebook.py
"""
from __future__ import annotations

import nbformat as nbf
from nbclient import NotebookClient

HERE = "/Users/uzzielperez/Desktop/AgentsRaymundusLlullus/lab3"
OUT = "raymundus_lab3_higgs.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md(
    "# Lab 3 · H → γγ: vibe → skill → agent → harness → langgraph\n\n"
    "One dummy physics analysis — **find a 125 GeV boson in a diphoton mass "
    "spectrum** (Gaussian signal on a falling background) — grown through five "
    "organisms. Same data every stage; the **diff is the lesson**.\n\n"
    "| stage | organism | new organ |\n|---|---|---|\n"
    "| 0 | amoeba | none |\n| 1 | skill | reusable versioned organ |\n"
    "| 2 | agent | loop + memory + reflex |\n| 3 | harness | unbribeable judge |\n"
    "| 4 | langgraph | routed spine |\n"))

cells.append(md("## Setup — the dummy data (truth hidden from the fit code)"))
cells.append(code(
    f"import sys; sys.path.insert(0, {HERE!r})\n"
    "import diphoton_data as D\n"
    "D.generate()\n"
    "masses, labels = D.load()\n"
    "print(f'{len(masses)} events, {labels.count(\"sig\")} signal, "
    "mass {min(masses):.1f}-{max(masses):.1f} GeV')\n"
    "print('truth (only the harness may read this):', D.M_H_TRUE, 'GeV')"))

cells.append(md("## Stage 0 · the AMOEBA (vibe coding)\n\n"
    "One blob: bin the histogram, point at the tallest bin. No fit, no "
    "background model, no verification. The tallest bin is where the "
    "**background** peaks, not the signal."))
cells.append(code(
    "import stage0_vibe as s0\n"
    "print('blob says the Higgs mass is', s0.find_higgs(), 'GeV -> wrong, and it cannot tell.')"))

cells.append(md("## Stage 1 · the SKILL\n\n"
    "A named, versioned, typed **organ**: Gaussian-on-exp fit, stdlib only. "
    "Reusable by every later stage. This is the unit that survives being moved "
    "between organisms."))
cells.append(code(
    "from skills.fit_diphoton import fit_diphoton, SKILL\n"
    "print(SKILL)\n"
    "print('skill fit:', fit_diphoton(masses))"))

cells.append(md("## Stage 2 · the AGENT (loop + memory + reflex)\n\n"
    "It loops over progressively tighter windows, keeps `memory.json`, and "
    "reverts a move if significance collapses (reflex). **But it grades itself "
    "on significance** — watch it lock onto the wrong answer."))
cells.append(code(
    "import os, json\n"
    "if os.path.exists('memory.json'): os.remove('memory.json')\n"
    "import stage2_agent as ag\n"
    "for _ in range(6):\n"
    "    ag.main()\n"
    "print('\\nAGENT SELF-GRADED BEST:', json.load(open('memory.json'))['best'])"))

cells.append(md("## Stage 3 · the HARNESS (oracle judge-of-done)\n\n"
    "A separate organ that scores a candidate against `truth.json`, which the "
    "fit code never opens. Deterministic, unbribeable. It immediately exposes "
    "the agent's self-chosen best as a **FAIL**."))
cells.append(code(
    "import harness\n"
    "best = json.load(open('memory.json'))['best']\n"
    "print('judge(agent best):', harness.judge(best).detail)\n"
    "print('judge(a tighter window):', harness.judge({'mass': 124.85}).detail)"))

cells.append(md("## Stage 4 · the LANGGRAPH (the routed spine)\n\n"
    "Same loop, but the **done-decision moves out of the brain into an edge**: "
    "`OBSERVE → PLAN → ACT → JUDGE →(fail) IMPROVE → PLAN / (pass) END`. "
    "`route()` is deterministic code; `judge()` is the oracle. The brain "
    "proposes, the **spine** decides — so the graph keeps going until the world "
    "agrees, which the self-graded agent could not."))
cells.append(code(
    "import stage4_graph as g4\n"
    "app = g4.build()\n"
    "out = app.invoke({})\n"
    "for line in out['trace']: print(line)\n"
    "print('FINAL:', out['result'], '->', out['verdict'].detail)"))

cells.append(md("## Takeaways\n\n"
    "- **vibe** can't tell 102 from 125 — no organs.\n"
    "- **skill** = reusable, versioned capability (stop rewriting the fit).\n"
    "- **agent** = loop+memory+reflex, but self-grading optimizes the *wrong "
    "objective* (significance, not accuracy).\n"
    "- **harness** = a judge the author can't bribe; turns 'done' into a fact.\n"
    "- **langgraph** = the loop as an inspectable, routed spine; certainty lives "
    "in code, judgment lives in the brain.\n\n"
    "Same thesis as the deck, on the data that found the Higgs."))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3",
                          "language": "python"}
nb.metadata.language_info = {"name": "python"}

NotebookClient(nb, timeout=120, kernel_name="python3",
               resources={"metadata": {"path": HERE}}).execute()
nbf.write(nb, OUT)
print("wrote", OUT, "with", len(nb.cells), "cells (executed)")
