#!/usr/bin/env python3
"""
Plots for hyper_RTE_space_angle_adaptive (run inside its output directory):

  1. relative L2 error of the scalar flux vs. number of dofs for all
     convergence_*.csv files (space-angle adaptive vs. space-only with a
     fixed angular level),
  2. the final adaptive angular mesh, coloured by the size of each slab's
     spatial mesh,
  3. the scalar flux and the intensity in the beam direction (final cycle).

usage:  python3 plot_space_angle.py [tag=space-angle] [output=space_angle_results.png]
        (tag = the run tag in the output file names, e.g. space-angle-sigma0.5-hg_0.8_16)
"""
import csv
import glob
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.tri import Triangulation


def read_vtk(fname):
    """deal.II ASCII VTK (UNSTRUCTURED_GRID of quads) -> points, quads, point data"""
    tok = open(fname).read().split()
    i = tok.index("POINTS")
    n = int(tok[i + 1])
    pts = np.array(tok[i + 3:i + 3 + 3 * n], dtype=float).reshape(n, 3)[:, :2]
    i = tok.index("CELLS")
    m = int(tok[i + 1])
    raw = np.array(tok[i + 3:i + 3 + 5 * m], dtype=int).reshape(m, 5)
    quads = raw[:, 1:]
    data = {}
    for k, t in enumerate(tok):
        if t == "SCALARS":
            name = tok[k + 1]
            start = tok.index("default", k) + 1
            data[name] = np.array(tok[start:start + n], dtype=float)
    return pts, quads, data


def plot_field(ax, fname, field, title, cmap="inferno"):
    pts, quads, data = read_vtk(fname)
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    tri = Triangulation(pts[:, 0], pts[:, 1], tris)
    v = np.maximum(data[field], 0.0)
    pc = ax.tripcolor(tri, v, shading="gouraud", cmap=cmap)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.colorbar(pc, ax=ax, shrink=0.8)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "space-angle"
    out = sys.argv[2] if len(sys.argv) > 2 else "space_angle_results.png"
    last = max(int(f.split("cycle")[-1].split(".")[0])
               for f in glob.glob(f"scalar_flux-{tag}-cycle*.vtk"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. convergence
    ax = axes[0, 0]
    for f in sorted(glob.glob("convergence_*.csv")):
        rows = list(csv.DictReader(open(f)))
        if not rows or rows[0]["relative_error"] in ("nan", ""):
            continue
        name = f[len("convergence_"):-4]
        dofs = [float(r["n_dofs"]) for r in rows]
        err = [float(r["relative_error"]) for r in rows]
        style = dict(lw=2.5, marker="o", color="C3") if name == tag else dict(lw=1.2, marker=".", ls="--")
        ax.loglog(dofs, err, label=name, **style)
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel(r"$\|\phi_h-\phi\|_{L^2}/\|\phi\|_{L^2}$")
    ax.set_title("searchlight, no scattering: scalar-flux error", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # 2. angular mesh
    ax = axes[0, 1]
    pts, quads, data = read_vtk(f"angular_mesh-{tag}-cycle{last}.vtk")
    polys = [pts[q] for q in quads]
    ncell = data["n_spatial_cells"][quads[:, 0]]
    pc = PolyCollection(polys, array=ncell, cmap="viridis", edgecolors="k", linewidths=0.3)
    ax.add_collection(pc)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$\varphi$")
    ax.set_ylabel(r"$\mu$")
    ax.set_title(f"angular mesh, cycle {last} (colour: spatial cells per slab)", fontsize=10)
    plt.colorbar(pc, ax=ax, shrink=0.8)

    # 3./4. fields
    plot_field(axes[1, 0], f"scalar_flux-{tag}-cycle{last}.vtk", "scalar_flux",
               f"scalar flux $\\phi_h$, cycle {last}")
    plot_field(axes[1, 1], f"intensity_beam-{tag}-cycle{last}.vtk", "intensity_beam_direction",
               r"intensity in the beam direction $(\varphi_0, \mu\approx 0)$")

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("written", out)


if __name__ == "__main__":
    main()
