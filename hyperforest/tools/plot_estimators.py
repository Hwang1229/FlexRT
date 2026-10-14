#!/usr/bin/env python3
"""
A posteriori estimators and hp decision rules (runs/estimators/run_all.sh),
4D phase space, 8 MPI ranks. Searchlight (sl, detector disk:0.85:0.6:0.05),
box source beta = 1 (src, detector disk:0.93:0.633:0.04 at r = 0.45; ring,
the ring 0.45 +- 0.04 around the source).

  estimators.png  "where": h-only Q1 runs marked by the jump, residual and
                  dual-weighted residual indicators (local / global enriched
                  adjoint): error of the quantity of interest, global errors
                  (searchlight: scalar flux and intensity; box source: far
                  field r > 0.2 on the 256^2 grid, l2 error on the circle
                  r = 0.45), effectivity indices
  hp.png          "how": h, uniform px=2 ps=1, hp with the modal rule and with
                  the enrichment prediction, with jump and with DWR marking
  stdout          markdown tables: the metrics at the last cycle and near 1M
                  dofs; per element Spearman rank correlations of the
                  indicators with the true local error ||I - u_h||^2_K and
                  the share of the error the marked elements hold (diag runs,
                  jump marking); far-field grid correlations as in
                  runs/ray_effect

usage: plot_estimators.py <run dir> <exact flux grid (beta = 1)>
"""
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hp_table import metrics  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
# categorical slots in fixed order (the validated reference palette, lines:
# adjacent pairs), markers as secondary encoding
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
CASE = {"sl": ("searchlight", "qdisk_0.85"), "src": ("source", "qdisk_0.93"), "ring": ("source", "qring")}


def read(f):
    with open(f) as fh:
        return list(csv.DictReader(fh))


def tag_of(d, case):
    name, q = CASE[case]
    for f in sorted(glob.glob(f"{d}/convergence-*.csv")):
        t = os.path.basename(f)[len("convergence-"):-4]
        if name in t and q in t:
            return t
    return None


def load(root, d, case, exact):
    """per cycle: the convergence / ray-effect metrics and the estimator line"""
    d = os.path.join(root, d)
    t = tag_of(d, case)
    if t is None:
        return None
    rows = metrics(d, t, exact if case != "sl" else None)  # exact: the grid file
    est = {int(r["cycle"]): r for r in read(f"{d}/estimators-{t}.csv")} if os.path.exists(
        f"{d}/estimators-{t}.csv") else {}
    for r in rows:
        e = est.get(r["cycle"])
        if e is None:
            continue
        f = {k: float(v) for k, v in e.items()}
        Je, Jh = f["J_exact"], f["J_h"]
        r["qoi"] = abs(Je - Jh) / abs(Je)
        r["J_err"] = Je - Jh
        r["eff_jump"] = f["eta_jump"] / f["I_err"] if f["I_err"] > 0 else np.nan
        r["eff_res"] = f["eta_res"] / f["I_err"] if f["I_err"] > 0 else np.nan
        r["eff_dwr"] = (f["eta_dwr"] + f["defect"]) / (Je - Jh)
        r["dwr_sumabs"] = f["eta_dwr_abs"] / abs(Je)
        r["enriched"] = f["enriched_solves"]
    return {"tag": t, "rows": rows, "dir": d, "timing": timings(f"{d}/{case}.log")}


def timings(log):
    """total wall time, the goal-estimation sections (adjoint, enriched adjoint,
    estimators: diagnostics unless the run marks by DWR), the enrichment
    prediction, and the peak memory of safe_run"""
    out = {"total": np.nan, "goal": 0.0, "predict": 0.0, "rss": np.nan}
    if not os.path.exists(log):
        return out
    for line in open(log):
        if "Total wallclock time elapsed" in line:
            out["total"] = float(line.split("|")[2].split("s")[0])
        elif line.startswith("| goal:"):
            out["goal"] += float(line.split("|")[4].split("s")[0])
        elif line.startswith("| refine: enrichment prediction"):
            out["predict"] += float(line.split("|")[4].split("s")[0])
        elif line.startswith("safe_run: peak RSS"):
            out["rss"] = float(line.split()[3])
    return out


def col(run, key):
    rows = [r for r in run["rows"] if key in r]
    return np.array([r["dofs"] for r in rows], float), np.array([r[key] for r in rows], float)


def style(ax, title, ylabel=None, log=True):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("dofs", fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)


def curves(ax, runs, key, legend=False):
    for k, (label, run) in enumerate(runs):
        if run is None:
            continue
        x, y = col(run, key)
        m = np.isfinite(y) & (y > 0 if ax.get_yscale() == "log" else np.isfinite(y))
        if m.any():
            ax.plot(x[m], y[m], color=SLOTS[k], marker=MARKERS[k], ms=4, lw=1.6, label=label)
    if legend:
        ax.legend(fontsize=7, frameon=False)


def near(run, key, target):
    """the value at the cycle with dofs closest to target (log scale)"""
    x, y = col(run, key)
    if len(x) == 0:
        return np.nan, 0
    k = int(np.argmin(np.abs(np.log(x / target))))
    return y[k], x[k]


def table(title, runs, keys, targets):
    print(f"\n### {title}\n")
    head = "| run | " + " | ".join(f"{k} @{t / 1e6:g}M" for t in targets for k, _ in keys) + " |"
    print(head)
    print("|" + "---|" * (1 + len(keys) * len(targets)))
    for label, run in runs:
        if run is None:
            continue
        cells = []
        for t in targets:
            for k, fmt in keys:
                v, n = near(run, k, t)
                cells.append(f"{v:{fmt}} ({n / 1e6:.1f}M)" if np.isfinite(v) else "-")
        print(f"| {label} | " + " | ".join(cells) + " |")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def marked_share(ind, err, frac=1 / 15):
    """share of the error in the top frac elements by ind, relative to the
    share the top frac elements by the error itself hold (oracle marking)"""
    n = max(1, int(frac * len(err)))
    by_ind = np.argsort(-ind)[:n]
    by_err = np.argsort(-err)[:n]
    return err[by_ind].sum() / err[by_err].sum()


def correlations(root):
    print("\n### Per element: Spearman rho with ||I - u_h||^2_K / share of the error marked (top N/15, "
          "relative to oracle marking); jump marking (diag/)\n")
    print("| case | cycle | elements | region | eta_jump | eta_res | abs(eta_dwr) |")
    print("|---|---|---|---|---|---|---|")
    for case in ("sl", "src"):
        d = os.path.join(root, "diag")
        t = tag_of(d, case)
        if t is None:
            continue
        files = sorted(glob.glob(f"{d}/est-{t}-cycle*.csv"), key=lambda f: int(f.split("cycle")[-1][:-4]))
        for f in files[-3:]:
            c = int(f.split("cycle")[-1][:-4])
            g = np.genfromtxt(f, delimiter=",", names=True)
            r = np.hypot(g["x"] - 0.5, g["y"] - 0.5)
            regions = [("all", r >= 0)] + ([("far r > 0.2", r > 0.2)] if case == "src" else [])
            for name, m in regions:
                err = g["err2"][m]
                cells = []
                for key in ("eta_jump2", "eta_res2", "eta_dwr"):
                    v = np.abs(g[key][m])
                    cells.append(f"{spearman(v, err):+.2f} / {marked_share(v, err):.2f}")
                print(f"| {case} | {c} | {m.sum()} | {name} | " + " | ".join(cells) + " |")
    # far-field grid densities vs |phi_h - phi|^2 (box source), as in runs/ray_effect
    d = os.path.join(root, "diag")
    t = tag_of(d, "src")
    if t is None or EXACT is None:
        return
    print("\n### Box source, 256^2 grid, far field r > 0.2: Spearman rho of the indicator densities with "
          "|phi_h - phi|^2 (diag/, jump marking)\n")
    print("| cycle | eta_x | eta_ang_jump | eta_res | eta_dwr |")
    print("|---|---|---|---|---|")
    files = sorted(glob.glob(f"{d}/indicator_grid-{t}-cycle*.csv"), key=lambda f: int(f.split("cycle")[-1][:-4]))
    for f in files[-3:]:
        c = int(f.split("cycle")[-1][:-4])
        gi = np.genfromtxt(f, delimiter=",", names=True)
        gf = np.genfromtxt(f"{d}/flux_grid-{t}-cycle{c}.csv", delimiter=",", names=True)
        rr = np.hypot(gf["x"] - 0.5, gf["y"] - 0.5)
        far = rr > 0.2
        e2 = (gf["phi_h"] - EXACT) ** 2
        cells = [f"{spearman(gi[k][far], e2[far]):+.2f}" for k in ("eta_x", "eta_ang_jump", "eta_res", "eta_dwr")]
        print(f"| {c} | " + " | ".join(cells) + " |")


def main():
    global EXACT
    root, exact_file = sys.argv[1], sys.argv[2]
    EXACT = np.genfromtxt(exact_file, delimiter=",", names=True)["phi"] if os.path.exists(exact_file) else None
    L = lambda d, c: load(root, d, c, exact_file)  # noqa: E731

    # ---- where ----
    where = {c: [("jump", L("jump", c)), ("residual", L("residual", c)), ("DWR, local z~", L("dwr-local", c)),
                 ("DWR, global z~", L("dwr", c))] for c in ("sl", "src")}
    ring = [("jump [ring J]", L("jump", "ring")), ("DWR (ring), global z~ [ring J]", L("dwr", "ring"))]
    fig, ax = plt.subplots(2, 5, figsize=(22, 8.4))
    for a in ax.flat:
        a.set_visible(False)

    def panel(a, title, runs, key, ylabel=None, log=True, legend=False):
        a.set_visible(True)
        style(a, title, ylabel, log)
        curves(a, runs, key, legend)

    panel(ax[0, 0], "searchlight: detector J, |J - J_h| / J", where["sl"], "qoi", legend=True)
    panel(ax[0, 1], "searchlight: scalar flux, rel. L2 error", where["sl"], "phi_fine")
    panel(ax[0, 2], "searchlight: intensity, rel. L2 error", where["sl"], "I")
    panel(ax[1, 0], "box source: detector J (r = 0.45), |J - J_h| / J", where["src"], "qoi", legend=True)
    panel(ax[1, 1], "box source: ring J (0.45 +- 0.04), |J - J_h| / J", ring, "qoi", legend=True)
    panel(ax[1, 2], "box source: far field r > 0.2, rel. l2 error", where["src"] + ring[1:], "far", legend=True)
    panel(ax[1, 3], "box source: circle r = 0.45, rel. l2 error", where["src"] + ring[1:], "circle")
    for r, c in ((0, "sl"), (1, "src")):
        a = ax[r, 4]
        a.set_visible(True)
        style(a, ("searchlight" if c == "sl" else "box source") + ": effectivity indices", log=False)
        runs = where[c]
        series = [("jump / ||I - I_h||", runs[0][1], "eff_jump"), ("residual / ||I - I_h||", runs[1][1], "eff_res"),
                  ("DWR local z~ / (J - J_h)", runs[2][1], "eff_dwr"), ("DWR global z~ / (J - J_h)", runs[3][1], "eff_dwr")]
        for k, (label, run, key) in enumerate(series):
            if run is None:
                continue
            x, y = col(run, key)
            a.plot(x, y, color=SLOTS[k], marker=MARKERS[k], ms=4, lw=1.6, label=label)
        a.axhline(1.0, color=MUTED, lw=0.8, ls="--")
        a.set_ylim(-1.5, 3.5)
        a.legend(fontsize=7, frameon=False)
    ax[0, 3].set_visible(True)
    ax[0, 3].axis("off")
    ax[0, 3].text(0.0, 0.95, "h refinement, Q1 x Q1, 8 MPI ranks\n\nmarking indicator:\n"
                  "  jump: sum over faces of h/2 int [u_h]^2\n"
                  "  residual: h^2 ||R||^2 + h || |s.n|^1/2 [u_h] ||^2\n"
                  "  DWR: |r_K(u_h)(z~ - z_h)|, z~ degrees +1,\n"
                  "     local (element problems) or global\n\n"
                  "effectivity of DWR: r(u_h)(z~) / (J - J_h)\n(meaningless where J - J_h changes sign)",
                  fontsize=8, color=INK, va="top", family="monospace")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "estimators.png"), dpi=120)
    plt.close(fig)

    # ---- how ----
    how = {c: [("h, jump", L("jump", c)), ("h, px=2 ps=1, jump", L("p21", c)), ("hp modal, jump", L("hp-modal", c)),
               ("hp enrich, jump", L("hp-enrich", c)), ("h, DWR", L("dwr", c)), ("hp modal, DWR", L("dwr-hp-modal", c)),
               ("hp enrich-goal, DWR", L("dwr-hp-enrich", c))] for c in ("sl", "src")}
    fig, ax = plt.subplots(2, 5, figsize=(23, 8.4))
    dwr_only = {c: [(l, r if "DWR" in l else None) for l, r in how[c]] for c in ("sl", "src")}
    for a, (title, c, key, runs) in zip(ax.flat, [
            ("searchlight: detector J, |J - J_h| / J", "sl", "qoi", how["sl"]),
            ("searchlight: DWR bound sum |eta_K| / J (DWR runs)", "sl", "dwr_sumabs", dwr_only["sl"]),
            ("searchlight: scalar flux, rel. L2 error", "sl", "phi_fine", how["sl"]),
            ("searchlight: intensity, rel. L2 error", "sl", "I", how["sl"]),
            (None, None, None, None),
            ("box source: detector J (r = 0.45), |J - J_h| / J", "src", "qoi", how["src"]),
            ("box source: DWR bound sum |eta_K| / J (DWR runs)", "src", "dwr_sumabs", dwr_only["src"]),
            ("box source: far field r > 0.2, rel. l2 error", "src", "far", how["src"]),
            ("box source: circle r = 0.45, rel. l2 error", "src", "circle", how["src"]),
            ("box source: circle r = 0.45, excess TV", "src", "tv", how["src"])]):
        if title is None:
            a.axis("off")
            for k, (label, _) in enumerate(how["sl"]):
                a.plot([], [], color=SLOTS[k], marker=MARKERS[k], ms=4, lw=1.6, label=label)
            a.legend(loc="center left", fontsize=9, frameon=False)
            continue
        style(a, title)
        curves(a, runs, key)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "hp.png"), dpi=120)
    plt.close(fig)

    # ---- where the angular resolution goes (box source): angular cells per point ----
    maps = [("jump marking", "jump", "src"), ("DWR, detector", "dwr", "src"), ("DWR, ring", "dwr", "ring")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    fields = []
    for title, d, c in maps:
        run = load(root, d, c, None)
        if run is None:
            fields.append(None)
            continue
        x, _ = col(run, "dofs")
        k = int(np.argmin(np.abs(np.log(x / 2.5e6))))
        f = f"{run['dir']}/indicator_grid-{run['tag']}-cycle{run['rows'][k]['cycle']}.csv"
        if not os.path.exists(f):
            fields.append(None)
            continue
        g = np.genfromtxt(f, delimiter=",", names=True)
        n = int(round(np.sqrt(len(g))))
        fields.append((np.log2(g["n_ang"].reshape(n, n)), x[k]))
    lo = min(v[0].min() for v in fields if v is not None)
    hi = max(v[0].max() for v in fields if v is not None)
    for a, (title, d, c), v in zip(ax, maps, fields):
        if v is None:
            a.axis("off")
            continue
        im = a.imshow(v[0], origin="lower", extent=(0, 1, 0, 1), cmap="Blues", vmin=lo, vmax=hi)
        cb = fig.colorbar(im, ax=a, fraction=0.046)
        cb.set_label("log2 (elements over x)", fontsize=8, color=MUTED)
        cb.ax.tick_params(labelsize=7, colors=MUTED)
        a.set_title(f"{title}: {v[1] / 1e6:.1f}M dofs", fontsize=9, color=INK, loc="left")
        a.tick_params(labelsize=7, colors=MUTED)
        t = np.linspace(0, 2 * np.pi, 200)
        if c == "src":
            a.plot(0.93 + 0.04 * np.cos(t), 0.633 + 0.04 * np.sin(t), color=INK, lw=1.2)
        else:
            for rr in (0.41, 0.49):
                a.plot(0.5 + rr * np.cos(t), 0.5 + rr * np.sin(t), color=INK, lw=0.8, ls="--")
        a.plot([0.4375, 0.5625, 0.5625, 0.4375, 0.4375], [0.4375, 0.4375, 0.5625, 0.5625, 0.4375], color=SLOTS[1], lw=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "angular_resolution.png"), dpi=120)
    plt.close(fig)

    # ---- tables ----
    keys = [("qoi", ".2e"), ("phi_fine", ".2e"), ("I", ".2e"), ("time", ".1f")]
    keys_src = [("qoi", ".2e"), ("grid", ".2e"), ("far", ".2e"), ("circle", ".2e"), ("tv", ".2f"), ("time", ".1f")]
    allruns = {c: where[c] + [r for r in how[c] if r[0] not in ("h, jump", "h, DWR")] for c in ("sl", "src")}
    for tgt in (1e6, 2.5e6):
        table(f"searchlight near {tgt / 1e6:g}M dofs", allruns["sl"], keys + [("dwr_sumabs", ".2e")], [tgt])
        table(f"box source near {tgt / 1e6:g}M dofs", allruns["src"] + ring, keys_src + [("dwr_sumabs", ".2e")], [tgt])
    print("\n### Cost of the whole run (wall time [s], 8 ranks): total, goal estimation (adjoint, enriched adjoint, "
          "indicators; diagnostics unless DWR marks), enrichment prediction; peak memory [MB]\n")
    print("| case | run | last dofs | total | goal | prediction | total - goal (diag. runs) | peak RSS |")
    print("|---|---|---|---|---|---|---|---|")
    for c in ("sl", "src"):
        for label, run in allruns[c] + (ring if c == "src" else []):
            if run is None:
                continue
            tm = run["timing"]
            own = tm["total"] - (tm["goal"] if "DWR" not in label else 0.0)
            print(f"| {c} | {label} | {run['rows'][-1]['dofs'] / 1e6:.2f}M | {tm['total']:.1f} | {tm['goal']:.1f} | "
                  f"{tm['predict']:.1f} | {own:.1f} | {tm['rss']:.0f} |")
    for c in ("sl", "src"):
        print(f"\n### {c}: effectivity indices by cycle (dofs: jump/||e||, residual/||e||, DWR local, DWR global)\n")
        runs = where[c]
        if any(r[1] is None for r in runs):
            continue
        for k in range(min(len(runs[0][1]["rows"]), len(runs[3][1]["rows"]))):
            def g(run, key):
                rows = run["rows"]
                return rows[k].get(key, np.nan) if k < len(rows) else np.nan
            print(f"  {g(runs[0][1], 'dofs'):>9} jump {g(runs[0][1], 'eff_jump'):.2f} res {g(runs[1][1], 'eff_res'):.2f}"
                  f"  | DWR local {g(runs[2][1], 'eff_dwr'):+.2f} (J err {g(runs[2][1], 'J_err'):+.2e})"
                  f"  | DWR global {g(runs[3][1], 'eff_dwr'):+.2f} (J err {g(runs[3][1], 'J_err'):+.2e})")
    correlations(root)


EXACT = None
if __name__ == "__main__":
    main()
