#!/usr/bin/env python3
"""
hp comparison of rte_phase_space (runs/hp/run_all.sh), 4D, 8 MPI ranks:
h-only Q1 x Q1, uniform px=2 ps=1, hp (default) and hp "p first", on the
searchlight and on the box source beta = 1, against the number of dofs:

  searchlight: scalar-flux error (4 x 4 sub-cells per moment-mesh leaf),
               intensity error in phase space
  box source:  scalar-flux error on the 256^2 grid (whole domain), far
               field r > 0.2, l2 error on the circle r = 0.45, share of the
               dofs in the near field r < 0.1
  degrees:     dofs by (px, ps) at the last cycle of the hp runs

usage: plot_hp.py <run dir> <exact flux grid (beta = 1)> <output.png>
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hp_table import metrics  # noqa: E402

# categorical slots 1-4 in fixed order (validated: tools/../dataviz palette),
# with markers as secondary encoding
RUNS = [("p11", "h only, Q1 x Q1", "#2a78d6", "o"),
        ("p21", "h only, px=2 ps=1", "#eb6834", "s"),
        ("hp", "hp", "#1baf7a", "^"),
        ("hp-pfirst", "hp, p first", "#eda100", "D")]
TAGS = {"sl": {"p11": "4d-solve-searchlight", "p21": "4d-solve-searchlight-p21",
               "hp": "4d-solve-searchlight-hp202", "hp-pfirst": "4d-solve-searchlight-hp202"},
        "src": {"p11": "4d-solve-source-beta1", "p21": "4d-solve-source-beta1-p21",
                "hp": "4d-solve-source-beta1-hp202", "hp-pfirst": "4d-solve-source-beta1-hp202"}}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def load(d, case, key):
    # every configuration in its own subdirectory (run_all.sh)
    return metrics(os.path.join(d, key), TAGS[case][key], EXACT if case == "src" else None)


def style(ax, title, ylabel=None):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("dofs", fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)


def main():
    global EXACT
    d, EXACT, out = sys.argv[1], sys.argv[2], sys.argv[3]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6))
    panels = [("sl", "phi_fine", axes[0, 0], "searchlight: scalar flux, relative L2 error"),
              ("sl", "I", axes[0, 1], "searchlight: intensity, relative L2 error (phase space)"),
              ("src", "grid", axes[0, 2], "box source: scalar flux, relative l2 error (256² grid)"),
              ("src", "far", axes[0, 3], "box source: far field r > 0.2, relative l2 error"),
              ("src", "circle", axes[1, 0], "box source: relative l2 error on the circle r = 0.45"),
              ("src", "near", axes[1, 1], "box source: share of the dofs in r < 0.1")]
    data = {}
    for case in ("sl", "src"):
        for key, label, color, marker in RUNS:
            try:
                data[case, key] = load(d, case, key)
            except (FileNotFoundError, OSError):
                pass
    for case, col, ax, title in panels:
        for key, label, color, marker in RUNS:
            rows = data.get((case, key))
            if not rows:
                continue
            x = [r["dofs"] for r in rows]
            y = [r[col] for r in rows]
            if col == "near":
                ax.semilogx(x, y, marker=marker, color=color, lw=2, ms=5, label=label)
            else:
                ax.loglog(x, y, marker=marker, color=color, lw=2, ms=5, label=label)
        style(ax, title)
        ax.legend(fontsize=7, frameon=False)
    axes[1, 1].set_ylim(0, 0.4)

    # dofs by degree class at the last cycle of the hp runs
    import csv
    for ax, case, title in ((axes[1, 2], "sl", "searchlight"), (axes[1, 3], "src", "box source")):
        labels, shares = [], {}
        classes = ["10", "11", "12", "20", "21", "22"]
        for key in ("hp", "hp-pfirst"):
            f = os.path.join(d, key, f"hp_stats_{TAGS[case][key]}.csv")
            if not os.path.exists(f):
                continue
            rows = list(csv.DictReader(open(f)))
            last = max(int(r["cycle"]) for r in rows)
            tot = sum(float(r["dofs"]) for r in rows if int(r["cycle"]) == last)
            sh = {c: 0.0 for c in classes}
            for r in rows:
                if int(r["cycle"]) == last:
                    sh[r["px"] + r["ps"]] = sh.get(r["px"] + r["ps"], 0.0) + float(r["dofs"]) / tot
            labels.append(f"{'hp' if key == 'hp' else 'hp, p first'}\n({tot / 1e6:.1f}M dofs)")
            shares[key] = sh
        # one hue per spatial degree, light -> dark with the angular degree
        tones = {"10": "#cfe0f6", "11": "#7fb0ea", "12": "#2a78d6", "20": "#f8d2c2", "21": "#f19a77",
                 "22": "#eb6834"}
        left = [0.0] * len(labels)
        for c in classes:
            vals = [shares[k][c] for k in shares]
            ax.barh(range(len(labels)), vals, left=left, color=tones[c], edgecolor="white", lw=2,
                    label=f"px={c[0]}, ps={c[1]}")
            for i, v in enumerate(vals):
                if v > 0.06:
                    ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color=INK)
            left = [a + b for a, b in zip(left, vals)]
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7, color=INK)
        ax.set_xlim(0, 1)
        style(ax, f"{title}: share of the dofs by degree, last cycle")
        ax.set_xlabel("share of the dofs", fontsize=8, color=MUTED)
        ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.suptitle("hyperforest route C, per-element degrees (hp), 4D, 8 MPI ranks", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
