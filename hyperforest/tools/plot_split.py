#!/usr/bin/env python3
"""
Direction split of the error indicator (rte_phase_space split_out=1, Q1 x
Q1, h-only): can spatial and angular errors be told apart? Per cycle, for
the box source beta = 1 and the searchlight (analyze_split.py):

  (a) agreement: share of the error (99 % of it, err-weighted) of the
      elements where the estimated split picks the same dominant direction
      as the true local approximation error (best_x vs best_s), for the
      modal split (top Legendre modes of u_h) and the jump split (face parts
      of eta^2); dashed: always guessing the majority direction
  (b) the same on the elements whose true split is decisive (factor > 4)
  (c) pollution: share of the error inside the element's own space (not
      local approximation error: transported)
  (d) box source: true angular / spatial approximation error by region

usage: plot_split.py <split dir> <output.png>
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_split import analyse, load  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def series(d, tag):
    files = sorted(glob.glob(f"{d}/split-{tag}-cycle*.csv"), key=lambda f: int(re.search(r"cycle(\d+)", f).group(1)))
    return [analyse(load(f)) for f in files]


def style(ax, title):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("cycle", fontsize=8, color=MUTED)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)


def main():
    d, out = sys.argv[1], sys.argv[2]
    cases = [("4d-solve-source-beta1", "box source", "-"), ("4d-solve-searchlight", "searchlight", ":")]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    for tag, name, ls in cases:
        rows = series(d, tag)
        c = list(range(len(rows)))
        base = [max(r["share_true_x"], 1 - r["share_true_x"]) for r in rows]
        ax[0].plot(c, [r["modal_agree"] for r in rows], ls, marker="o", color=BLUE, lw=2, ms=5, label=f"{name}: modal")
        ax[0].plot(c, [r["jump_agree"] for r in rows], ls, marker="s", color=ORANGE, lw=2, ms=5, label=f"{name}: jump")
        ax[0].plot(c, base, ls, color=MUTED, lw=1, label=f"{name}: majority guess")
        ax[1].plot(c, [r["modal_agree_dec"] for r in rows], ls, marker="o", color=BLUE, lw=2, ms=5, label=f"{name}: modal")
        ax[1].plot(c, [r["jump_agree_dec"] for r in rows], ls, marker="s", color=ORANGE, lw=2, ms=5, label=f"{name}: jump")
        ax[2].plot(c, [r["pollution"] for r in rows], ls, marker="o", color=AQUA, lw=2, ms=5, label=f"{name}: all")
        ax[2].plot(c, [r["far_pollution"] for r in rows], ls, marker="^", color=BLUE, lw=2, ms=5, label=f"{name}: r > 0.2")
        if "source" in tag:
            for reg, col, mk in (("near", ORANGE, "o"), ("mid", AQUA, "s"), ("far", BLUE, "^")):
                v = [r[reg + "_bs_bx"] for r in rows]
                ax[3].semilogy(c[1:], v[1:], marker=mk, color=col, lw=2, ms=5,
                               label={"near": "r < 0.1", "mid": "0.1 < r < 0.2", "far": "r > 0.2"}[reg])
    style(ax[0], "(a) dominant direction right (error-weighted)")
    style(ax[1], "(b) the same, elements with a decisive true split")
    style(ax[2], "(c) error inside the element's space (pollution)")
    style(ax[3], "(d) box source: angular / spatial best-approx. error")
    ax[0].set_ylim(0.4, 1.02)
    ax[1].set_ylim(0.4, 1.02)
    ax[2].set_ylim(0, 1)
    ax[3].axhline(1, color=MUTED, lw=1)
    for a in ax:
        a.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Direction split of the indicator vs the true error (Q1 x Q1, h only, 4D, 8 ranks)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
