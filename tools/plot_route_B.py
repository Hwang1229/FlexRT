#!/usr/bin/env python3
"""
Plots for hyper_RTE_space_angle_adaptive_B (route B: one angular tree per
spatial cell), searchlight without scattering. Run inside its output
directory:

  1. relative L2 error of the scalar flux vs. dofs, route B against route A
     (convergence_*.csv of route A from the directory given as argument),
  2. the spatial mesh coloured by the number of angular cells |T(K)| of each
     spatial cell,
  3. the angular trees T(K) of the cells at the sample points (on the beam
     near the inflow, on the beam at x = 0.5, off the beam),
  4. the scalar flux.

usage:  python3 plot_route_B.py [route_A_dir=../space_angle] [cycle=last] [output=route_B_searchlight.png]
"""
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.tri import Triangulation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_space_angle import read_vtk  # noqa: E402


def convergence(f):
    rows = list(csv.DictReader(open(f)))
    return [float(r["n_dofs"]) for r in rows], [float(r["relative_error"]) for r in rows]


def main():
    dir_a = sys.argv[1] if len(sys.argv) > 1 else "../space_angle"
    tag = "B-space-angle"
    cycles = sorted(int(f.split("cycle")[-1].split(".")[0]) for f in glob.glob(f"solution-{tag}-cycle*.vtk"))
    cyc = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "last" else cycles[-1]
    out = sys.argv[3] if len(sys.argv) > 3 else "route_B_searchlight.png"

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 6)

    # 1. convergence
    ax = fig.add_subplot(gs[0, 0:2])
    curves = [(f"{dir_a}/convergence_space-angle.csv", "route A: space-angle", dict(color="C0", marker="o", lw=2)),
              (f"convergence_{tag}.csv", "route B: space-angle", dict(color="C3", marker="s", lw=2.5)),
              (f"{dir_a}/convergence_space-only-L3.csv", "route A: space only, L=3", dict(color="C0", ls="--", marker=".")),
              ("convergence_B-space-only-L3.csv", "route B: space only, L=3", dict(color="C3", ls="--", marker="."))]
    for f, label, style in curves:
        if os.path.exists(f):
            d, e = convergence(f)
            ax.loglog(d, e, label=label, **style)
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel(r"$\|\phi_h-\phi\|_{L^2}/\|\phi\|_{L^2}$")
    ax.set_title("searchlight, no scattering", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    pts, quads, data = read_vtk(f"solution-{tag}-cycle{cyc}.vtk")
    polys = [pts[q] for q in quads]  # VTK quads are counter-clockwise

    # 2. |T(K)| on the spatial mesh
    ax = fig.add_subplot(gs[0, 2:4])
    nT = data["n_angular_cells"][quads[:, 0]]
    pc = PolyCollection(polys, array=nT, cmap="viridis", norm=LogNorm(vmin=4, vmax=max(5, nT.max())),
                        edgecolors="w", linewidths=0.15)
    ax.add_collection(pc)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"cycle {cyc}: angular cells per spatial cell $|T(K)|$", fontsize=10)
    plt.colorbar(pc, ax=ax, shrink=0.85)

    # 4. scalar flux
    ax = fig.add_subplot(gs[0, 4:6])
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    tri = Triangulation(pts[:, 0], pts[:, 1], tris)
    pc = ax.tripcolor(tri, np.maximum(data["scalar_flux"], 0), shading="gouraud", cmap="inferno")
    ax.set_aspect("equal")
    ax.set_title(r"scalar flux $\phi_h$", fontsize=10)
    plt.colorbar(pc, ax=ax, shrink=0.85)

    # 3. angular trees at the sample points (also marked in panel 2)
    rows = list(csv.DictReader(open(f"angular_trees-{tag}-cycle{cyc}.csv")))
    names = ["on the beam, x = 0.06", "on the beam, x = 0.5", "off the beam"]
    for p in range(3):
        r = [x for x in rows if int(x["point"]) == p]
        if not r:
            continue
        ax = fig.add_subplot(gs[1, 2 * p:2 * p + 2])
        boxes = [[(float(x["phi_lo"]), float(x["mu_lo"])), (float(x["phi_hi"]), float(x["mu_lo"])),
                  (float(x["phi_hi"]), float(x["mu_hi"])), (float(x["phi_lo"]), float(x["mu_hi"]))] for x in r]
        lev = np.array([int(x["level"]) for x in r])
        pc = PolyCollection(boxes, array=lev, cmap="plasma", edgecolors="k", linewidths=0.3)
        pc.set_clim(0, 6)
        ax.add_collection(pc)
        ax.axvline(np.pi / 8, color="c", lw=0.8, ls=":")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"$\varphi$")
        ax.set_ylabel(r"$\mu$")
        ax.set_title(f"$T(K)$ at ({float(r[0]['x']):.2f}, {float(r[0]['y']):.2f}), {names[p]}: "
                     f"{len(r)} cells", fontsize=9)
        plt.colorbar(pc, ax=ax, shrink=0.85, label="level")
        fig.axes[1].plot(float(r[0]["x"]), float(r[0]["y"]), "r*", ms=9)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("written", out)


if __name__ == "__main__":
    main()
