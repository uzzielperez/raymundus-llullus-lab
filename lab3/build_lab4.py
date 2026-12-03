"""
build_lab4.py -- Lab 4: DISCOVERY WITHOUT TRUTH.

A Colab-playable notebook where the judge holds NO truth value. The agent is
never told M_H and never gets a number to aim at. The verifier is built the only
way physics can: a CONTROL region (expect nothing), a SECOND INDEPENDENT
DETECTOR (different resolution, same bump), and a 5-sigma gate on
data-minus-prediction. Truth exists in the simulator and is read by no one.

Run with the higgs venv (has nbformat):
    ../higgs/.venv/bin/python build_lab4.py
"""
from __future__ import annotations
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md(
    "# Lab 4 · Discovery **without truth**\n\n"
    "Lab 3 cheated: `truth.json` held `M_H = 125` and the judge compared against "
    "it -- a god's-eye truth we injected, so the judge was unbribeable only "
    "because we **rigged the universe**. Real physicists have no such file. They "
    "never verify against *truth*; they verify against things **independent of "
    "the person wanting the result**.\n\n"
    "This lab removes the injection. The agent is never told the mass and gets no "
    "number to aim at. The verifier is the only thing physics can actually use:\n\n"
    "1. a **control region** -- a sideband where you *expect* nothing; if your "
    "method 'discovers' there, your method is broken;\n"
    "2. a **second, independent detector** -- different resolution, different "
    "noise; a bump that appears in *both* is not one detector's artifact;\n"
    "3. a **5-sigma gate** on the excess over a fitted background prediction.\n\n"
    "Truth exists in the simulator. **No code reads it.** Run all."))

# ------------------------------------------------------------------ data -----
C.append(md(
    "## 1 · The data -- truth exists, but is read by no one\n\n"
    "Two detectors see the *same* physics with *different* eyes: detector A has "
    "resolution 2 GeV, detector B has resolution 3.5 GeV and its own noise seed. "
    "A control band (150-170 GeV) is pure background -- there is no Higgs there. "
    "The hidden mass is written to `truth.json` and **only the final unblinding "
    "peeks**, after the verdict is already locked."))
C.append(code('''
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
ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]"); ax.set_ylabel("events")
ax.set_title("two independent detectors + a control band (no truth shown)")
ax.legend(); plt.tight_layout(); plt.show()
'''))

# ------------------------------------------------------------- the fit -------
C.append(md(
    "## 2 · The measurement -- fit a bump, report a mass (no truth available)\n\n"
    "The agent's only job: scan the spectrum for an excess over a smooth "
    "background and report the mass of the largest one. It has **no target** -- "
    "nothing to aim at, nothing to overfit to. It just looks for the biggest "
    "bump."))
C.append(code('''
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
'''))

# ------------------------------------------------------ the verifier ---------
C.append(md(
    "## 3 · The verifier -- three checks, **none of which is truth**\n\n"
    "This is the whole point. The judge does not know 125 and does not care. It "
    "asks three questions whose answers are *independent of anyone's wish*:\n\n"
    "- **control:** is the control band flat? (if a 'bump' shows up there, the "
    "method is broken -- reject everything)\n"
    "- **consistency:** do two independent detectors agree on the mass?\n"
    "- **significance:** is the excess over the fitted background ≥ 5σ?"))
C.append(code('''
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
'''))

# ------------------------------------------------------ unblinding -----------
C.append(md(
    "## 4 · Unblinding -- *only now* do we peek\n\n"
    "The verdict is locked. **Only after** the claim is fixed do we open "
    "`truth.json` -- not to decide, but to *grade the method*. This is the real "
    "order of operations: the verifier never used the truth; the truth only tells "
    "*us*, after the fact, whether the independent checks happened to be right."))
C.append(code('''
true = json.load(open("truth.json"))["M_H_TRUE"]   # peek AFTER the verdict
print(f"verdict was: {'DISCOVERY' if verdict else 'no claim'}")
print(f"detectors said {mA:.1f} / {mB:.1f} GeV;  hidden truth was {true:.1f} GeV")
print(f"the independent checks pointed at {abs((mA+mB)/2-true):.1f} GeV from truth "
      f"-- WITHOUT ever seeing it.")
'''))

# ------------------------------------------------------ the cheat, exposed ---
C.append(md(
    "## 5 · The cheat, exposed -- what the control region is *for*\n\n"
    "Now run the **same** verifier on a detector that has *no* Higgs -- pure "
    "background. A method that claims a discovery here is broken, and the control "
    "region catches it. This is how physicists know their verifier is honest: not "
    "by trusting it, but by **trying to fool it** and watching it refuse."))
C.append(code('''
rng=random.Random(7)
detNULL=[_bkg(rng) for _ in range(N_BKG)]        # NO signal at all
mN,_=find_bump(detNULL)
print("a HIGGS-FREE detector; the biggest fluctuation is at", f"{mN:.1f} GeV")
print("VERIFIER on null data (must say 'no claim'):")
_ = verifier(mN, mN, detNULL, detNULL)
print("\\nIf it had said DISCOVERY, we would NOT trust the real result either.")
'''))

# ------------------------------------------------------ takeaways ------------
C.append(md(
    "## Takeaways\n\n"
    "- A verifier is **not** a truth oracle. It is the strongest adversary you can "
    "build that the person being verified **cannot edit**.\n"
    "- Physics buys independence structurally: **control regions** (catch a broken "
    "method), **a second detector** (catch one team's artifact), **a 5σ statistic** "
    "(reproducible by anyone), **blinding** (remove the temptation).\n"
    "- `truth.json` in Lab 3 was a *rigged universe*. Here it exists but is read "
    "by no analysis code -- only the post-hoc unblinding peeks, to grade the "
    "method, never to make the claim.\n"
    "- The agent got *no target*. It found the bump because the bump is real, and "
    "the verifier approved because the evidence is independent -- not because "
    "anything compared to 125.\n\n"
    "Same rule as always, now honest: **the verifier must be something the person "
    "wanting the discovery cannot move.**"))

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {
    "colab": {"provenance": [], "collapsed_sections": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
}
for c in nb.cells:
    if c.cell_type == "code":
        c["outputs"] = []; c["execution_count"] = None
    c.pop("id", None)
nbf.write(nb, "raymundus_lab4_no_truth_COLAB.ipynb")
print("wrote raymundus_lab4_no_truth_COLAB.ipynb with", len(nb.cells), "cells")
