#!/usr/bin/env python3
"""
Polynomial degrees in space (px) and angle (ps) for rte_phase_space:
searchlight (scalar-flux error) and box source beta = 1 (scalar-flux error,
ray-effect error on the circle r = 0.45 and its excess azimuthal TV).

usage: python3 plot_degrees.py <run dir> <output.png>
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEGREES = ["11", "12", "21", "22"]
STYLE = {"11": "o-", "12": "s-", "21": "^-", "22": "D-"}


def read(fname):
    with open(fname) as f:
        return list(csv.DictReader(f))


def suffix(p):
    return "" if p == "11" else "-p" + p


def main():
    run, out = sys.argv[1], sys.argv[2]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for p in DEGREES:
        label = f"px={p[0]}, ps={p[1]}"
        f = f"{run}/convergence-4d-solve-searchlight{suffix(p)}.csv"
        if os.path.exists(f):
            rows = read(f)
            axes[0].loglog([float(r["dofs"]) for r in rows], [float(r["phi_err_rel"]) for r in rows],
                           STYLE[p], label=label, ms=4)
        f = f"{run}/convergence-4d-solve-source-beta1{suffix(p)}.csv"
        if os.path.exists(f):
            rows = read(f)
            axes[1].loglog([float(r["dofs"]) for r in rows], [float(r["phi_err_rel"]) for r in rows],
                           STYLE[p], label=label, ms=4)
        f = f"{run}/ray_effect_4d-solve-source-beta1{suffix(p)}.csv"
        if os.path.exists(f):
            rows = [r for r in read(f) if abs(float(r["r"]) - 0.45) < 1e-9]
            dofs = [float(r["n_dofs"]) for r in rows]
            axes[2].loglog(dofs, [float(r["l2_rel"]) for r in rows], STYLE[p], label=label, ms=4)
            axes[3].loglog(dofs, [max(float(r["tv_h"]) - float(r["tv_exact"]), 1e-3) for r in rows],
                           STYLE[p], label=label, ms=4)
    titles = ["searchlight: scalar flux, relative L2 error",
              "box source, beta = 1: scalar flux, relative L2 error",
              "box source: relative l2 error on the circle r = 0.45",
              "box source: excess azimuthal TV on r = 0.45 (rays)"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("dofs")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("hyperforest route C: polynomial degree in space (px) and angle (ps), 8 MPI ranks",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
