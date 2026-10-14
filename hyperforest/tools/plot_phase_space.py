#!/usr/bin/env python3
"""
Plots for examples/rte_phase_space (hyperforest, isotropic phase-space AMR).

usage: python3 plot_phase_space.py <run dir> <tag> <cycle> <output.png> [routeA.csv ...]

  4D (tag 4d-*): convergence | scalar flux + moment mesh | spatial mesh seen
                 by the beam direction | angular mesh at a point on the beam
  5D (tag 5d-*): convergence | scalar flux in the plane z = z(beam at x=0.5)
                 | spatial mesh of the beam direction in that plane

Route A convergence files (cycle,...,n_dofs,...,relative_error) can be
given for comparison.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.tri import Triangulation

VTK_ORDER = [0, 1, 3, 2, 4, 5, 7, 6]


def read_vtk(fname):
    """legacy ASCII VTK written by rte_phase_space -> corner points
    (lexicographic per cell), cell levels, corner values"""
    tok = open(fname).read().split()
    i = tok.index("POINTS")
    n = int(tok[i + 1])
    pts = np.array(tok[i + 3:i + 3 + 3 * n], dtype=float).reshape(n, 3)
    i = tok.index("CELLS")
    m = int(tok[i + 1])
    npc = n // m if m else 4
    i = tok.index("CELL_DATA")
    k = tok.index("default", i) + 1
    level = np.array(tok[k:k + m], dtype=int)
    i = tok.index("POINT_DATA")
    k = tok.index("default", i) + 1
    val = np.array(tok[k:k + n], dtype=float)
    pts = pts.reshape(m, npc, 3)
    val = val.reshape(m, npc)
    lex_pts = np.empty_like(pts)
    lex_val = np.empty_like(val)
    for k in range(npc):  # file point k is lexicographic corner VTK_ORDER[k]
        lex_pts[:, VTK_ORDER[k]] = pts[:, k]
        lex_val[:, VTK_ORDER[k]] = val[:, k]
    return lex_pts, level, lex_val


def quads_plot(ax, pts, val, title, cmap="inferno", edges=True, xlabel="x", ylabel="y", vmax=None):
    """quads with lexicographic corners 0..3: Gouraud-shaded values + edges"""
    m = len(pts)
    xy = pts[:, :4, :2].reshape(-1, 2)
    v = np.maximum(val[:, :4].reshape(-1), 0.0)
    base = 4 * np.arange(m)[:, None]
    tris = np.vstack([base + [0, 1, 3], base + [0, 3, 2]])
    tri = Triangulation(xy[:, 0], xy[:, 1], tris)
    pc = ax.tripcolor(tri, v, shading="gouraud", cmap=cmap, vmin=0, vmax=vmax)
    if edges:
        polys = pts[:, [0, 1, 3, 2], :2]
        ax.add_collection(PolyCollection(polys, facecolors="none", edgecolors=(0.6, 0.8, 1.0, 0.5),
                                         linewidths=0.25))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.colorbar(pc, ax=ax, shrink=0.8)


def z_slice(pts, val, z0):
    """hexes (lexicographic corners) cut by the plane z = z0 -> quads"""
    zlo, zhi = pts[:, 0, 2], pts[:, 4, 2]
    sel = (zlo <= z0) & (zhi > z0)
    p, v = pts[sel], val[sel]
    t = ((z0 - p[:, 0, 2]) / (p[:, 4, 2] - p[:, 0, 2]))[:, None]
    qp = (1 - t[:, :, None]) * p[:, :4] + t[:, :, None] * p[:, 4:]
    qv = (1 - t) * v[:, :4] + t * v[:, 4:]
    return qp, qv


def read_csv(fname, xkey, ykey):
    with open(fname) as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r[xkey]) for r in rows]), np.array([float(r[ykey]) for r in rows])


def main():
    run, tag, cycle, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    route_a = sys.argv[5:]
    is5d = tag.startswith("5d")
    ncol = 3 if is5d else 4
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.6))

    ax = axes[0]
    for fname, label, style in [
        (f"{run}/convergence-{tag}.csv", "hyperforest: isotropic $2^D$ (adaptive)", "o-"),
        (f"{run}/convergence-{tag}-uniform.csv", "hyperforest: uniform", "s--"),
    ]:
        if os.path.exists(fname):
            x, y = read_csv(fname, "dofs", "phi_err_rel")
            ax.loglog(x, y, style, label=label, ms=4)
    for fname in route_a:
        x, y = read_csv(fname, "n_dofs", "relative_error")
        name = os.path.basename(fname).replace("convergence_", "").replace(".csv", "")
        ax.loglog(x, y, "^-" if "space-angle" in name else "v:", label="route A: " + name, ms=4)
    ax.set_xlabel("dofs")
    ax.set_ylabel(r"$\|\phi-\phi_h\|_{L^2}/\|\phi\|_{L^2}$")
    ax.set_title("searchlight, scalar flux error", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)

    suffix = f"{tag}-cycle{cycle}.vtk"
    if not is5d:
        pts, lev, val = read_vtk(f"{run}/flux-{suffix}")
        quads_plot(axes[1], pts, val, f"scalar flux on the moment mesh ({len(pts)} cells)")
        pts, lev, val = read_vtk(f"{run}/dirslice-{suffix}")
        quads_plot(axes[2], pts, val,
                   f"$I(x, s_{{beam}})$: spatial factors of the {len(pts)} elements\n"
                   "whose angular factor contains the beam direction")
        pts, lev, val = read_vtk(f"{run}/ptslice-{suffix}")
        quads_plot(axes[3], pts, val,
                   f"$I(x_0, s)$: angular factors of the {len(pts)} elements\n"
                   "whose spatial factor contains $x_0$ (on the beam axis)",
                   xlabel=r"$\varphi$", ylabel=r"$\mu$")
        axes[3].set_aspect("auto")
        for a in axes[1:3]:
            a.set_aspect("equal")
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
    else:
        # plane through the beam axis at x = 0.5
        phi0, mu0, z0b = np.pi / 8, 0.25, 0.35
        z0 = z0b + 0.5 * mu0 / (np.sqrt(1 - mu0 ** 2) * np.cos(phi0))
        pts, lev, val = read_vtk(f"{run}/flux-{suffix}")
        qp, qv = z_slice(pts, val, z0)
        quads_plot(axes[1], qp, qv, f"scalar flux, plane z = {z0:.3f} (moment mesh)")
        pts, lev, val = read_vtk(f"{run}/dirslice-{suffix}")
        qp, qv = z_slice(pts, val, z0)
        quads_plot(axes[2], qp, qv, f"$I(x, s_{{beam}})$, plane z = {z0:.3f}:\n"
                                    "spatial factors of the beam-direction elements")
        for a in axes[1:]:
            a.set_aspect("equal")
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
