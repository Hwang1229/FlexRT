#!/usr/bin/env python3
"""Per-cycle metrics of rte_phase_space runs (box source / searchlight):
dofs, scalar-flux error (3 x 3 Gauss points per moment-mesh leaf, and with
4 x 4 sub-cells: phi_fine), whole-domain and far-field (r > 0.2) errors on
the 256^2 flux grid against the exact grid (box source), l2 error and
excess TV on the circle r = 0.45, and the near-field (r < 0.1) dof fraction
from hp_stats_<tag>.csv.

usage: hp_table.py <dir> <tag> [exact grid csv]
"""
import csv, glob, os, re, sys
import numpy as np


def read(f):
    with open(f) as fh:
        return list(csv.DictReader(fh))


def grid_errors(grid_file, exact):
    """relative l2 errors on the 256^2 grid: whole domain, far field r > 0.2"""
    g = np.genfromtxt(grid_file, delimiter=",", names=True)
    r = np.hypot(g["x"] - 0.5, g["y"] - 0.5)
    out = []
    for m in (r >= 0, r > 0.2):
        e = exact[m]
        out.append(float(np.sqrt(((g["phi_h"][m] - e) ** 2).sum() / (e ** 2).sum())))
    return out


def metrics(d, tag, exact_file=None):
    conv = read(f"{d}/convergence-{tag}.csv")
    out = []
    exact = None
    if exact_file and os.path.exists(exact_file):
        exact = np.genfromtxt(exact_file, delimiter=",", names=True)["phi"]
    ray = {}
    if os.path.exists(f"{d}/ray_effect_{tag}.csv"):
        for r in read(f"{d}/ray_effect_{tag}.csv"):
            if abs(float(r["r"]) - 0.45) < 1e-9:
                ray[int(r["cycle"])] = float(r["l2_rel"]), float(r["tv_h"]) - float(r["tv_exact"])
    near = {}
    if os.path.exists(f"{d}/hp_stats_{tag}.csv"):
        acc = {}
        for r in read(f"{d}/hp_stats_{tag}.csv"):
            c = int(r["cycle"])
            a = acc.setdefault(c, [0.0, 0.0])
            a[0] += float(r["near_dofs"]); a[1] += float(r["dofs"])
        near = {c: a[0] / a[1] for c, a in acc.items()}
    for r in conv:
        c = int(r["cycle"])
        row = {"cycle": c, "dofs": int(float(r["dofs"])), "phi": float(r["phi_err_rel"]),
               "phi_fine": float(r.get("phi_err_fine") or "nan"), "I": float(r["I_err_rel"]),
               "time": float(r["time"])}
        gf = f"{d}/flux_grid-{tag}-cycle{c}.csv"
        row["grid"], row["far"] = (grid_errors(gf, exact) if exact is not None and os.path.exists(gf)
                                   else (float("nan"), float("nan")))
        row["circle"], row["tv"] = ray.get(c, (float("nan"), float("nan")))
        row["near"] = near.get(c, float("nan"))
        out.append(row)
    return out


if __name__ == "__main__":
    d, tag = sys.argv[1], sys.argv[2]
    ex = sys.argv[3] if len(sys.argv) > 3 else None
    print(f"{'cycle':>5} {'dofs':>9} {'phi':>9} {'phi_fine':>9} {'I':>9} {'grid':>9} {'far':>9} {'r=.45':>9} "
          f"{'TVex':>7} {'near':>6} {'time':>7}")
    for r in metrics(d, tag, ex):
        print(f"{r['cycle']:5d} {r['dofs']:9d} {r['phi']:9.3e} {r['phi_fine']:9.3e} {r['I']:9.3e} {r['grid']:9.3e} "
              f"{r['far']:9.3e} {r['circle']:9.3e} {r['tv']:7.2f} {r['near']:6.3f} {r['time']:7.2f}")
