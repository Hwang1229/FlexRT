#!/usr/bin/env python3
"""
Figures for the optics cases of examples/rte_phase_space (graded index,
reflecting walls, Fresnel interfaces).

usage: python3 plot_optics.py <runs dir> <output prefix> [all|brdf]

  <prefix>_exact.png      convergence against exact ray-traced solutions
                          (mirror box, graded-index searchlights) and the
                          scalar flux of each case
  <prefix>_enclosures.png wall fluxes of the graded-index enclosures of Haque
                          et al. with their reference values; temperature of
                          the graded slabs against the closed form (38)
  <prefix>_brdf.png       directionally diffuse floor (brdf-box, JQSRT 2023
                          Fig. 16): scalar flux for a_b = 0.3, 0.2, 0.1, eq. (15)
                          as printed, profiles of the reflected beam, angular
                          distribution where the beam hits the floor
  <prefix>_parabola.png   parabolic reflector (JQSRT 2023 Sec. 4.2): scalar
                          flux, profiles through the focus against exact ray
                          tracing, convergence
  (runs dir/brdf; with "brdf" only these two)
"""
import csv
import glob
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_phase_space import quads_plot, read_vtk  # noqa: E402


def read_csv(fname):
    with open(fname) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def last_cycle(pattern):
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: int(f.split("cycle")[1].split(".")[0]))


def sample_quads(pts, val, xs, ys):
    """values of bilinear quads (lexicographic corners) at the points; nan outside"""
    q = pts[:, :4, :2]
    lo, hi = q.min(axis=1) - 1e-12, q.max(axis=1) + 1e-12
    out = np.full(len(xs), np.nan)
    for i, (x, y) in enumerate(zip(xs, ys)):
        for c in np.nonzero((lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y))[0]:
            a = b = 0.5
            for _ in range(30):
                N = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
                J = np.column_stack([np.array([b - 1, 1 - b, -b, b]) @ q[c], np.array([a - 1, -a, 1 - a, a]) @ q[c]])
                d = np.linalg.solve(J, N @ q[c] - [x, y])
                a, b = a - d[0], b - d[1]
                if abs(d).max() < 1e-14:
                    break
            if -1e-9 <= a <= 1 + 1e-9 and -1e-9 <= b <= 1 + 1e-9:
                out[i] = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]) @ val[c, :4]
                break
    return out


def brdf_figures(run, prefix):
    d = os.path.join(run, "brdf")
    tag = "4d-solve-brdf-box-walls_2_b{}"
    # ---- directionally diffuse floor
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2))
    fields = {}
    for ab in ["0.3", "0.2", "0.1", "1"]:
        for lit in ["", "-literal"]:
            f = last_cycle(f"{d}/flux-{tag.format(ab)}{lit}-cycle*.vtk")
            if f:
                fields[ab + lit] = read_vtk(f)
    vmax = max(np.percentile(fields[k][2], 99.9) for k in ["0.3", "0.2", "0.1"])
    for a, ab in zip(axes[0], ["0.3", "0.2", "0.1"]):
        pts, lev, val = fields[ab]
        quads_plot(a, pts, val, rf"$a_b$ = {ab}: scalar flux $G$ ({len(pts)} moment-mesh leaves)",
                   cmap="turbo", edges=False, vmax=vmax)
        a.set_aspect("equal")
    a = axes[1, 0]
    pts, lev, val = fields["0.1-literal"]
    quads_plot(a, pts, val, r"$a_b$ = 0.1, eq. (15) as printed (not normalized)", cmap="turbo", edges=False,
               vmax=vmax)
    a.set_aspect("equal")
    a = axes[1, 1]
    ys = np.linspace(0.0, 1.0, 401)
    xs = np.full_like(ys, 0.75)
    styles = [("0.1", "C0", "-"), ("0.2", "C1", "-"), ("0.3", "C2", "-"), ("1", "k", "-"),
              ("0.1-literal", "C0", "--"), ("0.3-literal", "C2", "--")]
    for key, color, ls in styles:
        if key in fields:
            pts, lev, val = fields[key]
            lab = (r"$a_b$ = " + key.replace("-literal", ", eq. (15) as printed")) if key != "1" else \
                r"$a_b$ = 1 (= uniformly diffuse)"
            a.plot(ys, sample_quads(pts, val, xs, ys), color=color, ls=ls, label=lab)
    a.set_xlabel("y")
    a.set_ylabel("G(0.75, y)")
    a.set_title("reflected beam across x = 0.75", fontsize=9)
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
    a = axes[1, 2]
    f = last_cycle(f"{d}/ptslice-{tag.format('0.2')}-cycle*.vtk")
    pts, lev, val = read_vtk(f)
    quads_plot(a, pts, val, r"$a_b$ = 0.2: $I(x_0, \varphi, \mu)$ at $x_0$ = (0.5, 0) and angular mesh",
               cmap="inferno", edges=True, xlabel=r"$\varphi$", ylabel=r"$\mu$")
    a.set_xlim(-np.pi, np.pi)
    a.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(prefix + "_brdf.png", dpi=130)
    print("wrote", prefix + "_brdf.png")

    # ---- parabolic reflector
    f = last_cycle(f"{d}/flux-4d-solve-parabola-parabola-cycle*.vtk")
    if f is None:
        return
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.6), gridspec_kw={"width_ratios": [1.6, 1, 1, 0.8]})
    pts, lev, val = read_vtk(f)
    a = axes[0]
    quads_plot(a, pts, val, f"parabolic reflector: scalar flux $G$ ({len(pts)} moment-mesh leaves)",
               cmap="turbo", edges=False)
    xp = np.linspace(-1, 1, 65)
    a.plot(xp, 0.25 + 0.75 * xp ** 2, "w-", lw=0.6)
    a.plot([0], [7 / 12], "w+", ms=10)
    a.set_aspect("equal")
    ex = np.loadtxt(f"{d}/parabola-exact-G.csv", delimiter=",", skiprows=1)
    for a, line, coord, lab in [(axes[1], 0, 1, "x (y = 7/12, through the focus)"),
                                (axes[2], 1, 2, "y (x = 0)")]:
        e = ex[ex[:, 0] == line]
        a.plot(e[:, coord], e[:, 3], "k--", label="exact (ray tracing, polygonal mirror)")
        a.plot(e[:, coord], sample_quads(pts, val, e[:, 1], e[:, 2]), "C3", label="hyperforest")
        a.set_xlabel(lab)
        a.set_ylabel("G")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    axes[1].set_title(f"through the focus (cycle {os.path.basename(f).split('cycle')[1][:-4]})", fontsize=9)
    axes[2].set_title("along the axis (focus at y = 7/12)", fontsize=9)
    axes[2].axvline(7 / 12, color="0.6", lw=0.8)
    c = read_csv(f"{d}/convergence-4d-solve-parabola-parabola.csv")
    a = axes[3]
    a.loglog(c["dofs"], c["I_err_rel"], "o-", ms=3)
    a.set_xlabel("dofs")
    a.set_ylabel(r"$\|I - I_h\|_{L^2} / \|I\|_{L^2}$ (phase space)")
    a.set_title("against exact ray tracing", fontsize=9)
    a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(prefix + "_parabola.png", dpi=130)
    print("wrote", prefix + "_parabola.png")


def main():
    run, prefix = sys.argv[1], sys.argv[2]
    if os.path.isdir(os.path.join(run, "brdf")):
        brdf_figures(run, prefix)
    if len(sys.argv) > 3 and sys.argv[3] == "brdf":
        return
    opt = os.path.join(run, "optics")
    grin = os.path.join(run, "grin")

    # ---- exact solutions
    cases = [("4d-solve-mirror-box-walls_2_s1", "mirror box: bottom mirror"),
             ("4d-solve-mirror-box-walls_1_s1_2_s1_3_s1", "mirror box: 3 mirrors"),
             ("4d-solve-grin-searchlight", r"graded searchlight $n = 1 + y/2$"),
             ("4d-solve-grin-searchlight-x", r"graded searchlight $n = 2/(1+2x)$")]
    cases = [c for c in cases if os.path.exists(f"{opt}/convergence-{c[0]}.csv")]
    fig, axes = plt.subplots(1, 1 + len(cases), figsize=(4.6 * (1 + len(cases)), 4.3))
    ax = axes[0]
    for tag, label in cases:
        d = read_csv(f"{opt}/convergence-{tag}.csv")
        ax.loglog(d["dofs"], d["I_err_rel"], "o-", ms=3, label=label)
    ax.set_xlabel("dofs")
    ax.set_ylabel(r"$\|I - I_h\|_{L^2} / \|I\|_{L^2}$ (phase space)")
    ax.set_title("against exact ray tracing", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    for a, (tag, label) in zip(axes[1:], cases):
        f = last_cycle(f"{opt}/flux-{tag}-cycle*.vtk")
        pts, lev, val = read_vtk(f)
        quads_plot(a, pts, val, f"{label}\nscalar flux on the moment mesh", edges=True)
        a.set_aspect("equal")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(prefix + "_exact.png", dpi=150)
    print("wrote", prefix + "_exact.png")

    # ---- enclosures and slabs
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    refs = {"grin-layered": {0: [(0.0, 9.09, "MC"), (0.32, 14.20, "MC peak"), (1.0, 2.07, "MC")],
                             0.5: [(0.0, 6.54, "MC"), (0.29, 9.18, "MC peak"), (1.0, 0.70, "MC")]},
            "grin-radial": {0: [(0.0, 10.97, "MFVM"), (1.0, 0.39, "MFVM")],
                            0.5: [(0.0, 12.96, "MFVM"), (1.0, 0.81, "MFVM")]}}
    for a, case in zip(axes[:2], ["grin-layered", "grin-radial"]):
        for om, color in [(0, "C0"), (0.5, "C1")]:
            tag = f"4d-solve-{case}-lin-uniform" + ("-omega0.50" if om else "")
            f = last_cycle(f"{grin}/wallflux-{tag}-cycle*.csv")
            if f is None:
                continue
            d = read_csv(f)
            a.plot(d["x"], d["q"], color=color, label=rf"hyperforest, $\omega$ = {om}")
            for x, q, src in refs[case][om]:
                a.plot([x], [q], "x", color=color, ms=8, mew=2)
        a.plot([], [], "kx", label="reference values quoted in Haque et al.")
        a.set_xlabel("x / H")
        a.set_ylabel(r"$q / \sigma T^4$ on the lower wall")
        a.set_title({"grin-layered": r"layered $n = 5\sqrt{1 - 0.9025 x^2}$, hot medium",
                     "grin-radial": r"radial $n = 5\sqrt{1 - 0.4356 r^2}$, hot left wall"}[case], fontsize=9)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)

    a = axes[2]
    f = last_cycle(f"{grin}/temperature-4d-solve-grin-slab-uniform-cycle*.csv")
    if f:
        d = read_csv(f)
        z = np.linspace(0, 1, 401)
        nz = 1.2 + 0.6 * z
        muc = np.sqrt(np.maximum(0, 1 - 1.2 ** 2 / nz ** 2))
        Tcf = ((1000 ** 4 * (1 - muc) + 1500 ** 4 * (1 + muc)) / 2) ** 0.25
        a.plot(z, Tcf, "k--", label="closed form (38), optically thin")
        a.plot(d["x"], d["T"], "C0", label="hyperforest")
        a.plot([0, 0.2, 1], [1323.9, 1400, 1458.6], "C3x", ms=8, mew=2, label="Haque et al. DG")
    a.set_xlabel("z / L")
    a.set_ylabel("T [K]")
    a.set_title(r"slab, $n = 1.2 + 0.6 z$, radiative equilibrium, $\tau = 0.01$", fontsize=9)
    a.grid(alpha=0.3)
    a.legend(fontsize=7)

    a = axes[3]
    for suffix, label, style in [("-nofresnel", "optically continuous interface", "C0"),
                                 ("", "Fresnel interface (new)", "C1")]:
        f = last_cycle(f"{grin}/temperature-4d-solve-grin-slab2-layers_2-uniform{suffix}-cycle*.csv")
        if f:
            d = read_csv(f)
            a.plot(d["x"], d["T"], style, label=label)
    a.plot([0, 0.5, 0.5, 1], [1209.56, 1290.94, 1443.28, 1478.85], "kx", ms=8, mew=2,
           label="Haque et al. Table 3 (continuous)")
    a.set_xlabel("z / L")
    a.set_ylabel("T [K]")
    a.set_title("two-layer graded slab", fontsize=9)
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(prefix + "_enclosures.png", dpi=150)
    print("wrote", prefix + "_enclosures.png")


if __name__ == "__main__":
    main()
