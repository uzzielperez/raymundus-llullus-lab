"""show.py -- inline plot helper for the live demo.

`show(fig, path)` saves the figure AND, when running under IPython (opencode /
Jupyter / Colab), displays it inline so the plot appears in the transcript.
Outside IPython it just prints the path.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from IPython.display import Image, display
    _IP = True
except ImportError:
    _IP = False


def show(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    if _IP:
        display(Image(filename=path))
    else:
        print(f"   [plot -> {path}]")
    return path
