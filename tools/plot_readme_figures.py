#!/usr/bin/env python3
"""
Figures for the cases of the top-level README that had none yet, made from
the outputs in runs/ and hyperforest/runs/:

  runs/plane_parallel/plane_parallel.png             I(x, mu) and convergence
  runs/plane_parallel_phase/plane_parallel_phase.png  the same with F2 scattering
  runs/axisymmetric/axisymmetric.png                  intensity slices mu = -0.5, 0, 0.5
  runs/hyper/hyper_space_adaptive.png                 original 2D space-adaptive program
  hyperforest/runs/slab4d/slab_comparison.png         slab (F2, sigma_s = 0.5): routes A, B, C
  runs/route_B_3d/route_B_3d.png                      route B, 3D searchlight slices

usage (from the repository root):  python3 tools/plot_readme_figures.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.tri import Triangulation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*p):
    return os.path.join(ROOT, *p)


def read_csv(fname):
    with open(fname) as f:
        return list(csv.DictReader(f))


def read_vtk(fname):
    """ASCII VTK unstructured grid (quads or pixels) -> points, cells, point data, cell data"""
    tok = open(fname).read().split()
    i = tok.index("POINTS")
    n = int(tok[i + 1])
    pts = np.array(tok[i + 3:i + 3 + 3 * n], dtype=float).reshape(n, 3)
    cells = None
    if "CELLS" in tok:
        i = tok.index("CELLS")
        m, size = int(tok[i + 1]), int(tok[i + 2])
        raw = np.array(tok[i + 3:i + 3 + size], dtype=int)
        npc = raw[0]
        cells = raw.reshape(m, npc + 1)[:, 1:]
    pdata, cdata = {}, {}
    section, count = None, 0
    k = 0
    while k < len(tok):
        t = tok[k]
        if t in ("POINT_DATA", "CELL_DATA"):
            section, count = t, int(tok[k + 1])
            k += 2
            continue
        if t == "SCALARS":
            name = tok[k + 1]
            start = tok.index("default", k) + 1
            vals = np.array(tok[start:start + count], dtype=float)
            (pdata if section == "POINT_DATA" else cdata)[name] = vals
            k = start + count
            continue
        k += 1
    return pts, cells, pdata, cdata


def quad_field(ax, pts, cells, values, cmap="inferno", edges=True, vmin=None, vmax=None):
    """Gouraud-shaded quads (deal.II vertex order 0 1 3 2 in VTK files: 0 1 2 3 counter-clockwise)"""
    tris = np.vstack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]])
    tri = Triangulation(pts[:, 0], pts[:, 1], tris)
    pc = ax.tripcolor(tri, values, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    if edges:
        ax.add_collection(PolyCollection(pts[cells][:, :, :2], facecolors="none",
                                         edgecolors=(0.6, 0.8, 1.0, 0.35), linewidths=0.25))
    return pc


def last(pattern_dir, prefix, suffix):
    files = [f for f in os.listdir(pattern_dir) if f.startswith(prefix) and f.endswith(suffix)]
    key = lambda f: int(f[len(prefix):-len(suffix)])
    return os.path.join(pattern_dir, max(files, key=key))


# ------------------------------------------------------------------ plane parallel
def plane_parallel(name, title):
    d = path("runs", name)
    rows = read_csv(last(d, "solution-amr-cycle", ".csv"))
    x = np.array([float(r["x"]) for r in rows])
    mu = np.array([float(r["mu"]) for r in rows])
    I = np.array([float(r["intensity"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tc = axes[0].tricontourf(x, mu, I, levels=40, cmap="inferno")
    plt.colorbar(tc, ax=axes[0], shrink=0.85, label="I")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel(r"$\mu$")
    axes[0].set_title(f"{title}: intensity I(x, $\\mu$), last AMR cycle", fontsize=9)
    ax = axes[1]
    for tab, style, label in [("amr", "o-", "AMR"), ("uniform", "s--", "uniform")]:
        t = read_csv(os.path.join(d, f"convergence_table_{tab}.csv"))
        n = [float(r["N_dofs"]) for r in t]
        ax.loglog(n, [float(r["L2_error"]) for r in t], style, ms=4, label=f"{label}, vs fine reference")
        if "L2_error_exact" in t[0] and t[0]["L2_error_exact"]:
            ax.loglog(n, [float(r["L2_error_exact"]) for r in t], style, ms=4, alpha=0.5,
                      label=f"{label}, vs exact solution")
    ax.set_xlabel("dofs")
    ax.set_ylabel(r"$\|I - I_h\|_{L^2}$")
    ax.set_title("convergence", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(d, f"{name}.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ axisymmetric
def axisymmetric():
    d = path("runs", "axisymmetric")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, mu in zip(axes, ["-0.500000", "0.000000", "0.500000"]):
        pts, _, pdata, _ = read_vtk(last(d, f"slice-mu{mu}-cycle", ".vtk"))
        tc = ax.tricontourf(pts[:, 0], pts[:, 1], pdata["intensity"], levels=40, cmap="inferno")
        plt.colorbar(tc, ax=ax, shrink=0.85)
        ax.set_xlabel("r")
        ax.set_ylabel(r"$\varphi$")
        ax.set_title(f"intensity, slice $\\mu$ = {float(mu):g} (last cycle)", fontsize=9)
    fig.tight_layout()
    out = os.path.join(d, "axisymmetric.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ original 2D program
def hyper_original():
    d = path("runs", "hyper")
    files = sorted(f for f in os.listdir(d) if f.startswith("solution-") and f.endswith(".vtk"))
    show = [files[0], files[len(files) // 2], files[-1]]
    fig, axes = plt.subplots(1, len(show), figsize=(4.6 * len(show), 4))
    for ax, f in zip(axes, show):
        pts, cells, pdata, _ = read_vtk(os.path.join(d, f))
        key = list(pdata)[0]
        pc = quad_field(ax, pts, cells, pdata[key])
        plt.colorbar(pc, ax=ax, shrink=0.85)
        ax.set_aspect("equal")
        ax.set_title(f"{f}: {len(cells)} cells", fontsize=9)
        ax.autoscale_view()
    fig.suptitle("hyper_RTE_space_adaptive_square: intensity of the first angular slab, adaptive cycles", fontsize=10)
    fig.tight_layout()
    out = os.path.join(d, "hyper_space_adaptive.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ slab: routes A, B, C
def slab():
    d = path("hyperforest", "runs", "slab4d")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    curves = [
        (path("runs", "slab_test", "convergence_space-angle-slab-sigma0.5-f2.csv"), "n_dofs", "relative_error", "route A", "o-"),
        (path("runs", "route_B", "convergence_B-space-angle-slab-sigma0.5-f2.csv"), "n_dofs", "relative_error", "route B", "s-"),
        (os.path.join(d, "convergence-4d-solve-slab-sigma0.50-f2.csv"), "dofs", "phi_err_rel", "route C (square)", "^-"),
        (os.path.join(d, "convergence-4d-solve-slab-sigma0.50-f2-distorted_0.25.csv"), "dofs", "phi_err_rel", "route C (distorted 0.25)", "v--"),
    ]
    for f, xk, yk, label, style in curves:
        if not os.path.exists(f):
            continue
        t = read_csv(f)
        if xk not in t[0]:  # route B uses n_dofs / relative_error too, guard other names
            xk = [k for k in t[0] if "dof" in k][0]
        if yk not in t[0]:
            yk = [k for k in t[0] if "err" in k][-1]
        ax.loglog([float(r[xk]) for r in t], [float(r[yk]) for r in t], style, ms=4, label=label)
    ax.set_xlabel("dofs")
    ax.set_ylabel(r"$\|\phi-\phi_h\|_{L^2}/\|\phi\|_{L^2}$")
    ax.set_title(r"slab, F2 scattering, $\sigma_s$ = 0.5: scalar-flux error vs 1D $S_N$", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    for ax, tag in zip(axes[1:], ["4d-solve-slab-sigma0.50-f2", "4d-solve-slab-sigma0.50-f2-distorted_0.25"]):
        f = last(d, f"flux-{tag}-cycle", ".vtk")
        pts, cells, pdata, _ = read_vtk(f)
        # the files store each cell's corners in VTK order 0 1 3 2 of the
        # lexicographic numbering: that is counter-clockwise already
        pc = quad_field(ax, pts, cells, pdata["value"], cmap="viridis")
        plt.colorbar(pc, ax=ax, shrink=0.85, label=r"$\phi_h$")
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"route C: scalar flux on the moment mesh\n{os.path.basename(f)}", fontsize=8)
    fig.tight_layout()
    out = os.path.join(d, "slab_comparison.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ route B 3D
def route_b_3d():
    d = path("runs", "route_B_3d")
    rows = read_csv(last(d, "slices-B-space-angle-3d-cycle", ".csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
    for p in (0, 1):
        sel = [r for r in rows if int(r["plane"]) == p]
        u = np.array([float(r["u"]) for r in sel])
        v = np.array([float(r["v"]) for r in sel])
        for j, (key, label, cmap) in enumerate([("scalar_flux", "scalar flux", "inferno"),
                                                ("n_angular_cells", "angular cells per spatial cell |T(K)|", "viridis")]):
            ax = axes[p, j]
            tc = ax.tricontourf(u, v, np.array([float(r[key]) for r in sel]), levels=40, cmap=cmap)
            plt.colorbar(tc, ax=ax, shrink=0.85)
            ax.set_aspect("equal")
            ax.set_title(f"{label}, " + ("plane z = 0.5" if p == 0 else "vertical plane through the beam"), fontsize=9)
    fig.suptitle("route B, 3D searchlight (last cycle)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(d, "route_B_3d.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    plane_parallel("plane_parallel", "plane parallel, no scattering")
    plane_parallel("plane_parallel_phase", "plane parallel, F2 scattering")
    axisymmetric()
    hyper_original()
    slab()
    route_b_3d()
