"""
stage2_agent.py — the AGENT. A loop with memory and a reflex.

What grew since the skill (stage 1):
  LOOP     — OBSERVE -> PLAN -> ACT -> IMPROVE, one move per run
  MEMORY   — memory.json: this run reads what the last run learned
  REFLEX   — if significance drops, revert the last move (no re-planning)
  SELF-STOP— it stops when the window is as tight as it dares

The agent still has NO external judge: it grades itself on its own
significance. That is exactly its weakness, and stage 3 fixes it. Run it
several times; memory.json carries the evolution across runs.
"""
from __future__ import annotations

import csv
import json
import os

import fitcore

MEMORY = "memory.json"
MENU = [(110.0, 140.0), (115.0, 135.0), (118.0, 132.0), (120.0, 130.0),
        (121.0, 129.0), (122.0, 128.0)]   # progressively tighter windows


def observe():
    masses = [float(r["m_yy"]) for r in csv.DictReader(open("diphoton.csv"))]
    return masses


def load_memory():
    if os.path.exists(MEMORY):
        return json.load(open(MEMORY))
    return {"step": 0, "best": None, "history": []}


def plan(mem):
    # pick the next tighter window from the menu; stop when exhausted
    i = mem["step"]
    if i >= len(MENU):
        return None
    return MENU[i]


def act(masses, window):
    return fitcore.fit(masses, window=window)


def reflex(prev, cur):
    # deterministic guard: if significance collapsed, undo the move
    if prev and cur["significance"] < prev["significance"] * 0.5:
        return prev
    return cur


def improve(mem, window, result):
    mem["history"].append({"window": list(window),
                           "mass": result["mass"],
                           "significance": result["significance"]})
    if mem["best"] is None or result["significance"] >= mem["best"]["significance"]:
        mem["best"] = {"window": list(window), **result}
    mem["step"] += 1
    json.dump(mem, open(MEMORY, "w"), indent=2)
    return mem


def main():
    masses = observe()
    mem = load_memory()
    window = plan(mem)
    if window is None:
        print("agent: memory says we are done. best =", mem["best"])
        return
    result = reflex(mem["best"], act(masses, window))
    mem = improve(mem, window, result)
    print(f"run {mem['step']}: window={window} -> mass={result['mass']} "
          f"signif={result['significance']}  (self-graded, no judge yet)")
    print("agent best so far:", mem["best"])


if __name__ == "__main__":
    main()
