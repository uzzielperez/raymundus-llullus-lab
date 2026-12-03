"""
stage4_graph.py — the LANGGRAPH. The same loop, now with a SPINE.

WHY a graph after the agent? The stage-2 agent decided "am I done?" from its
own self-grade and got stuck. A StateGraph makes that decision EXPLICIT and
ROUTED:

    OBSERVE -> PLAN -> ACT -> JUDGE ->(fail)-> IMPROVE -> PLAN
                          \\->(pass)-> END

The rationale, organ by organ:
  * the EDGE (JUDGE -> pass/fail) is deterministic code, not model vibes --
    this is the spinal cord. The brain (fit) proposes, the spine (judge) decides.
  * the JUDGE node calls the unbribeable harness (stage 3), so "done" is a
    fact about the world, not the agent's opinion.
  * the LOOP is a graph edge, so the control flow is inspectable/drawable --
    you can read the whole policy in ten lines.
  * state (TypedDict) is the single shared memory every node reads/writes.

Run it: it keeps tightening the window until the ORACLE passes, then stops --
which the self-graded agent could not do.
"""
from __future__ import annotations

import csv
from typing import TypedDict

from langgraph.graph import StateGraph, END

import fitcore
import harness

MENU = [(110.0, 140.0), (115.0, 135.0), (118.0, 132.0), (120.0, 130.0),
        (121.0, 129.0), (122.0, 128.0)]


class State(TypedDict, total=False):
    masses: list
    step: int
    window: tuple
    result: dict
    verdict: object
    trace: list


def observe(state: State) -> State:
    masses = [float(r["m_yy"]) for r in csv.DictReader(open("diphoton.csv"))]
    return {"masses": masses, "step": 0, "trace": []}


def plan(state: State) -> State:
    i = state["step"]
    return {"window": MENU[min(i, len(MENU) - 1)]}


def act(state: State) -> State:
    return {"result": fitcore.fit(state["masses"], window=state["window"])}


def judge(state: State) -> State:
    return {"verdict": harness.judge(state["result"])}


def route(state: State) -> str:
    # the SPINE: deterministic, no model call decides the next edge
    if state["verdict"].passed:
        return "done"
    if state["step"] >= len(MENU) - 1:
        return "done"          # budget exhausted -- stop honestly
    return "improve"


def improve(state: State) -> State:
    tr = state["trace"] + [f"step {state['step']}: win={state['window']} "
                           f"mass={state['result']['mass']} "
                           f"{state['verdict'].detail}"]
    return {"step": state["step"] + 1, "trace": tr}


def build():
    g = StateGraph(State)
    g.add_node("observe", observe)
    g.add_node("plan", plan)
    g.add_node("act", act)
    g.add_node("judge", judge)
    g.add_node("improve", improve)
    g.set_entry_point("observe")
    g.add_edge("observe", "plan")
    g.add_edge("plan", "act")
    g.add_edge("act", "judge")
    g.add_conditional_edges("judge", route, {"improve": "improve", "done": END})
    g.add_edge("improve", "plan")
    return g.compile()


if __name__ == "__main__":
    app = build()
    out = app.invoke({})
    for line in out["trace"]:
        print(line)
    print("FINAL:", out["result"], "->", out["verdict"].detail)
