"""
stage0_vibe.py — the AMOEBA. One blob, no organs.

Task: "find the Higgs in the diphoton mass." The vibe-coded answer is a single
undifferentiated function: bin the histogram, point at the biggest bin, call it
the mass. No fit, no background model, no memory, no verification.

Run it. It prints a number and says "done". That number is wrong and the blob
cannot tell you by how much, or even that it should check. This is the baseline.
"""
import csv


def find_higgs(path="diphoton.csv"):
    masses = []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            masses.append(float(row["m_yy"]))
    # "analysis": one-bin-per-GeV histogram, return the tallest bin's center.
    bins = {}
    for m in masses:
        b = int(m)
        bins[b] = bins.get(b, 0) + 1
    peak = max(bins, key=bins.get)
    return float(peak)


if __name__ == "__main__":
    mass = find_higgs()
    print(f"best guess for the Higgs mass: {mass:.1f} GeV")
    print("done")
