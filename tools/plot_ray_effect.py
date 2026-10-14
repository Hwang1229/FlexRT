#!/usr/bin/env python3
"""
Ray-effect benchmark (case=source) of the three space-angle adaptive DG
solvers: route A (hyper_RTE_space_angle_adaptive, space-angle adaptive and
space-only with a fixed angular level L = S_N-like), route B
(hyper_RTE_space_angle_adaptive_B) and route C (hyperforest rte_phase_space).
Run inside runs/ray_effect after run_all.sh:

  python3 ../../tools/plot_ray_effect.py [beta=1] [target_dofs=2e6]

Writes
  fields_beta<b>.png      log10 phi of the exact solution and of the runs at
                          the cycle closest to target_dofs; relative error
  metrics_beta<b>.png     global and far-field (r > 0.2) L2 error, circle error
                          and excess azimuthal total variation at r = 0.45 vs. dofs
  circle_beta<b>.png      phi_h / phi on the circle r = 0.45 (first quadrant)
  indicators_beta<b>.png  error density vs. the spatial / angular indicator
                          densities (adaptive runs, cycle closest to 5e5 dofs)
  summary_beta<b>.md      tables: metrics at target dofs and at the last
                          cycle; far-field fractions of error and indicators
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

# reference palette (dataviz skill): categorical slots in fixed order,
# one-hue sequential ramp, blue <-> red diverging with a gray midpoint
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
NEUTRAL = "#8a8983"
TEXT2 = "#52514e"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#a32b2b"])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 9,
                     "axes.grid": False, "legend.frameon": False})

CENTRE, R_FAR = 0.5, 0.2


def runs(beta):
    """name -> (directory, tag, convergence file, dofs column, error column)"""
    r = {"A adaptive": ("routeA", f"space-angle-source-beta{beta}"),
         "B adaptive": ("routeB", f"B-space-angle-source-beta{beta}"),
         "C adaptive": ("routeC", f"4d-solve-source-beta{beta}")}
    for L in range(1, 5):
        r[f"A fixed L={L}"] = ("routeA", f"space-only-source-beta{beta}-L{L}")
        r[f"B fixed L={L}"] = ("routeB", f"B-space-only-source-beta{beta}-L{L}")
    out = {}
    for name, (d, tag) in r.items():
        conv = (f"{d}/convergence-{tag}.csv" if d == "routeC" else f"{d}/convergence_{tag}.csv")
        if os.path.exists(conv) and os.path.exists(f"{d}/ray_effect_{tag}.csv"):
            out[name] = (d, tag, conv)
    return out


def convergence(conv):
    rows = list(csv.DictReader(open(conv)))
    dk = "dofs" if "dofs" in rows[0] else "n_dofs"
    ek = "phi_err_rel" if "phi_err_rel" in rows[0] else "relative_error"
    return np.array([float(x[dk]) for x in rows]), np.array([float(x[ek]) for x in rows])


def ray(d, tag):
    rows = list(csv.DictReader(open(f"{d}/ray_effect_{tag}.csv")))
    out = {}
    for x in rows:
        r = float(x["r"])
        out.setdefault(r, []).append([float(x[k]) for k in
                                      ("cycle", "n_dofs", "l2_rel", "max_rel", "tv_h", "tv_exact")])
    return {r: np.array(v) for r, v in out.items()}


def grid(f, col=2):
    d = np.loadtxt(f, delimiter=",", skiprows=1, usecols=col)
    n = int(round(np.sqrt(len(d))))
    return d.reshape(n, n)


def grid_header(f):
    return open(f).readline().strip().split(",")


def closest_cycle(d, tag, target):
    r = ray(d, tag)
    v = next(iter(r.values()))
    k = int(np.argmin(np.abs(np.log(v[:, 1] / target))))
    return int(v[k, 0]), int(v[k, 1])


def far_mask(n):
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x)
    return np.hypot(X - CENTRE, Y - CENTRE) > R_FAR


def fmt_dofs(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def fields_figure(beta, R, exact, target):
    names = [n for n in ["A fixed L=2", "A fixed L=4", "A adaptive", "B adaptive", "C adaptive"] if n in R]
    fig, ax = plt.subplots(2, len(names) + 1, figsize=(2.6 * (len(names) + 1), 5.4), constrained_layout=True)
    vmax = exact.max()
    norm = LogNorm(vmin=vmax * 10 ** -2.5, vmax=vmax)
    ext = [0, 1, 0, 1]
    ax[0, 0].imshow(np.maximum(exact, norm.vmin), origin="lower", extent=ext, cmap=SEQ, norm=norm)
    ax[0, 0].set_title("exact (uncollided)")
    ax[1, 0].axis("off")
    th = np.linspace(0, 2 * np.pi, 200)
    for j, name in enumerate(names, start=1):
        d, tag, _ = R[name]
        c, n = closest_cycle(d, tag, target)
        f = grid(f"{d}/flux_grid-{tag}-cycle{c}.csv")
        im = ax[0, j].imshow(np.maximum(f, norm.vmin), origin="lower", extent=ext, cmap=SEQ, norm=norm)
        ax[0, j].set_title(f"{name}\ncycle {c}, {fmt_dofs(n)} dofs")
        e = ax[1, j].imshow((f - exact) / exact, origin="lower", extent=ext, cmap=DIV,
                            norm=TwoSlopeNorm(0, -0.5, 0.5))
        ax[1, j].plot(CENTRE + 0.45 * np.cos(th), CENTRE + 0.45 * np.sin(th), color=TEXT2, lw=0.6, ls=":")
        ax[1, j].set_title("(phi_h - phi) / phi")
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(im, ax=ax[0, :], shrink=0.8, label="scalar flux (log scale)")
    fig.colorbar(e, ax=ax[1, 1:], shrink=0.8, label="relative error (clipped at 50%)")
    fig.suptitle(f"Box source, beta = {beta}: ray effects (dotted: circle r = 0.45 of the metric)",
                 color=TEXT2)
    fig.savefig(f"fields_beta{beta}.png", dpi=130)
    plt.close(fig)


def metrics_figure(beta, R, exact):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6), constrained_layout=True)
    ax = axs.ravel()
    r_far = 0.45
    for name, (d, tag, conv) in R.items():
        if name.startswith("B fixed"):
            continue
        dofs, err = convergence(conv)
        far = np.array([far_error(d, tag, c, exact) for c in range(len(dofs))])
        osc = np.array([oscillation(d, tag, c, exact) for c in range(len(dofs))])
        rr = ray(d, tag)[r_far]
        if name.endswith("adaptive"):
            kw = dict(color=SERIES["ABC".index(name[0])], lw=2, marker="o", ms=4, label=name, zorder=3)
        else:
            kw = dict(color=NEUTRAL, lw=1.2, marker="s", ms=3, zorder=2,
                      label="A fixed angular level L (S_N-like)" if name == "A fixed L=1" else None)
        ys = [err, far, rr[:, 2], osc, np.maximum(rr[:, 4] - rr[:, 5], 1e-3)]
        xs = [dofs, dofs, rr[:, 1], dofs, rr[:, 1]]
        for a, x, y in zip(ax, xs, ys):
            a.loglog(x, y, **kw)
            if not name.endswith("adaptive"):
                a.annotate(name[-3:], (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                           color=TEXT2, va="center")
    ax[0].set_title("scalar flux, relative L2 error (domain)")
    ax[1].set_title(f"relative l2 error, far field r > {R_FAR}")
    ax[2].set_title(f"relative l2 error on the circle r = {r_far}")
    ax[3].set_title(f"oscillation of phi_h / phi on the circle r = {r_far}\n(RMS around its mean: ray effects only)")
    ax[4].set_title(f"excess azimuthal TV, r = {r_far}\n(TV(phi_h) - TV(phi)) / mean(phi)")
    for a in ax[:5]:
        a.set_xlabel("dofs")
        a.grid(True, which="major", color="#e6e5e1", lw=0.6)
    handles, labels = ax[0].get_legend_handles_labels()
    ax[5].axis("off")
    ax[5].legend(handles, labels, loc="center", fontsize=9)
    fig.suptitle(f"Box source, beta = {beta}", color=TEXT2)
    fig.savefig(f"metrics_beta{beta}.png", dpi=130)
    plt.close(fig)


def indicator_stats(d, tag, c, exact):
    """far-field fractions of error^2 and indicators, and rank correlations"""
    f = f"{d}/indicator_grid-{tag}-cycle{c}.csv"
    hdr = grid_header(f)
    phi = grid(f"{d}/flux_grid-{tag}-cycle{c}.csv")
    e2 = (phi - exact) ** 2
    far = far_mask(len(exact))
    out = {"err2": (e2[far].sum() / e2.sum(), 1.0)}
    for name in ("eta_x", "eta_ang_jump", "eta_ang_inflow"):
        if name in hdr:
            v = grid(f, hdr.index(name))
            rho = spearman(v[far], e2[far])
            out[name] = (v[far].sum() / max(v.sum(), 1e-300), rho)
    return out


def far_error(d, tag, c, exact):
    """relative l2 error of phi_h on the grid points with r > R_FAR"""
    far = far_mask(len(exact))
    f = grid(f"{d}/flux_grid-{tag}-cycle{c}.csv")
    return float(np.sqrt(((f - exact)[far] ** 2).sum() / (exact[far] ** 2).sum()))


def oscillation(d, tag, c, exact, r=0.45):
    """RMS of phi_h / phi around its mean on the circle r: the ray-effect part
    of the circle error, blind to a uniform bias (e.g. the mu -> 1 pole error
    of the z-invariant problem in near void)"""
    _, v = circle_values(grid(f"{d}/flux_grid-{tag}-cycle{c}.csv"), r)
    _, e = circle_values(exact, r)
    u = v / e
    return float(np.sqrt(np.mean((u / u.mean() - 1.0) ** 2)))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def indicators_figure(beta, R, exact, target=5e5):
    names = [n for n in ["A adaptive", "A fixed L=2", "B adaptive", "C adaptive"] if n in R]
    fig, ax = plt.subplots(len(names), 3, figsize=(8.4, 2.7 * len(names)), constrained_layout=True)
    for i, name in enumerate(names):
        d, tag, _ = R[name]
        c, n = closest_cycle(d, tag, target)
        f = f"{d}/indicator_grid-{tag}-cycle{c}.csv"
        if not os.path.exists(f):
            c -= 1
            f = f"{d}/indicator_grid-{tag}-cycle{c}.csv"
        hdr = grid_header(f)
        e2 = (grid(f"{d}/flux_grid-{tag}-cycle{c}.csv") - exact) ** 2
        panels = [("|phi_h - phi|^2", e2), ("eta_x density", grid(f, hdr.index("eta_x"))),
                  ("eta_angle density", grid(f, hdr.index("eta_ang_jump")) +
                   (grid(f, hdr.index("eta_ang_inflow")) if "eta_ang_inflow" in hdr else 0))]
        for j, (title, v) in enumerate(panels):
            vmax = np.percentile(v, 99.5)
            im = ax[i, j].imshow(np.clip(v, vmax * 1e-3, vmax), origin="lower", extent=[0, 1, 0, 1], cmap=SEQ,
                                 norm=LogNorm(vmin=vmax * 1e-3, vmax=vmax))
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            ax[i, j].set_title(f"{name}, cycle {c}: {title}" if j == 0 else title)
            th = np.linspace(0, 2 * np.pi, 200)
            ax[i, j].plot(CENTRE + R_FAR * np.cos(th), CENTRE + R_FAR * np.sin(th), color=TEXT2, lw=0.6,
                          ls=":")
        fig.colorbar(im, ax=ax[i, :], shrink=0.9, label="3 decades below 99.5th pct")
    fig.suptitle(f"Where the error is vs. where the indicators point (beta = {beta}); dotted: r = {R_FAR}",
                 color=TEXT2)
    fig.savefig(f"indicators_beta{beta}.png", dpi=130)
    plt.close(fig)


def circle_values(g, r, m=2880):
    from scipy.ndimage import map_coordinates
    n = g.shape[0]
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    return th, map_coordinates(g, [(CENTRE + r * np.sin(th)) * n - 0.5, (CENTRE + r * np.cos(th)) * n - 0.5],
                               order=1)


def circle_figure(beta, R, exact, target, r=0.45):
    """phi_h / phi on the circle r around the source, first quadrant"""
    groups = [["A adaptive", "B adaptive", "C adaptive"], ["A fixed L=1", "A fixed L=2", "A fixed L=3", "A fixed L=4"]]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, constrained_layout=True)
    th, e = circle_values(exact, r)
    for a, names in zip(ax, groups):
        for k, name in enumerate(names):
            if name not in R:
                continue
            d, tag, _ = R[name]
            c, n = closest_cycle(d, tag, target)
            _, v = circle_values(grid(f"{d}/flux_grid-{tag}-cycle{c}.csv"), r)
            color = SERIES["ABC".index(name[0])] if name.endswith("adaptive") else \
                ["#c3c2b7", "#8a8983", "#52514e", "#0b0b0b"][k]
            a.plot(np.degrees(th), v / e, color=color, lw=1.4, label=f"{name} ({fmt_dofs(n)} dofs)")
        if names[0].startswith("A fixed"):
            for L, ls in ((1, "-"), (2, ":")):
                for b in np.arange(0, 91, 90 / 2 ** L):
                    a.axvline(b, color="#e6e5e1" if L == 2 else "#c3c2b7", lw=0.8, ls=ls, zorder=0)
        a.axhline(1.0, color=TEXT2, lw=0.8)
        a.set_ylabel("phi_h / phi")
        a.legend(loc="upper right", fontsize=7, ncol=2)
    ax[1].set_xlim(0, 90)
    ax[1].set_xlabel("azimuth around the source centre [deg] (vertical lines: angular cell edges, L = 1 solid, L = 2 dotted)")
    ax[0].set_title(f"Scalar flux on the circle r = {r} around the source (beta = {beta}), first quadrant")
    fig.savefig(f"circle_beta{beta}.png", dpi=130)
    plt.close(fig)


def summary(beta, R, exact, target):
    lines = [f"# Ray-effect benchmark, beta = {beta}\n",
             f"## At the cycle closest to {fmt_dofs(target)} dofs\n",
             "| run | cycle | dofs | phi L2 rel (domain) | far field r>0.2 (grid) | l2 rel r=0.15 | r=0.30 | "
             "r=0.45 | max dev r=0.45 | TV_h r=0.45 (exact) | osc r=0.45 (mean removed) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ["A fixed L=1", "A fixed L=2", "A fixed L=3", "A fixed L=4", "A adaptive",
             "B fixed L=1", "B fixed L=2", "B fixed L=3", "B fixed L=4", "B adaptive", "C adaptive"]
    for which in ("target", "last"):
        if which == "last":
            lines += ["", "## Last cycle\n", lines[2], lines[3]]
        for name in order:
            if name not in R:
                continue
            d, tag, conv = R[name]
            dofs, err = convergence(conv)
            rr = ray(d, tag)
            c = closest_cycle(d, tag, target)[0] if which == "target" else len(dofs) - 1
            row = [name, str(c), fmt_dofs(dofs[c]), f"{err[c]:.3e}", f"{far_error(d, tag, c, exact):.3e}"]
            for r in (0.15, 0.3, 0.45):
                row.append(f"{rr[r][c, 2]:.3f}")
            row += [f"{rr[0.45][c, 3]:.3f}", f"{rr[0.45][c, 4]:.2f} ({rr[0.45][c, 5]:.3f})",
                    f"{oscillation(d, tag, c, exact):.4f}"]
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"## Indicators: far-field (r > {R_FAR}) fraction and Spearman correlation with "
                  "|phi_h - phi|^2 on far-field grid points\n",
              "| run | cycle | dofs | err^2 far | eta_x far (rho) | eta_ang_jump far (rho) | "
              "eta_ang_inflow far (rho) |", "|---|---|---|---|---|---|---|"]
    for name in ["A fixed L=2", "A fixed L=3", "A adaptive", "B fixed L=2", "B adaptive", "C adaptive"]:
        if name not in R:
            continue
        d, tag, conv = R[name]
        dofs, _ = convergence(conv)
        for c in range(len(dofs) - 1):
            if not os.path.exists(f"{d}/indicator_grid-{tag}-cycle{c}.csv"):
                continue
            s = indicator_stats(d, tag, c, exact)
            cell = lambda k: f"{s[k][0]:.2f} ({s[k][1]:+.2f})" if k in s else "-"
            lines.append(f"| {name} | {c} | {fmt_dofs(dofs[c])} | {s['err2'][0]:.2f} | {cell('eta_x')} | "
                         f"{cell('eta_ang_jump')} | {cell('eta_ang_inflow')} |")
    open(f"summary_beta{beta}.md", "w").write("\n".join(lines) + "\n")


def main():
    args = dict(a.split("=") for a in sys.argv[1:])
    beta = args.get("beta", "1")
    target = float(args.get("target_dofs", "2e6"))
    exact = grid(f"exact/phi_exact_2d_beta{beta}.csv")
    R = runs(beta)
    fields_figure(beta, R, exact, target)
    metrics_figure(beta, R, exact)
    indicators_figure(beta, R, exact)
    circle_figure(beta, R, exact, target)
    summary(beta, R, exact, target)


if __name__ == "__main__":
    main()
