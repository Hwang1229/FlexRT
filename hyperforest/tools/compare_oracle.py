#!/usr/bin/env python3
"""
Oracle upper bounds for learned estimators (runs/ai/run_oracle.sh) and their
computable counterparts (qoi=efar, runs/ai/run_efar.sh) against the
baselines of runs/estimators: box source beta = 1, scalar-flux error
(domain), far field r > 0.2 on the 256^2 grid, l2 error and excess total
variation on the circle r = 0.45, for every cycle above 0.4M dofs.

usage (from hyperforest/):  python3 tools/compare_oracle.py
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hp_table import metrics  # noqa: E402

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXACT = os.path.join(H, "..", "runs", "ray_effect", "exact", "phi_exact_2d_beta1.csv")
RUNS = [("jump, h", "runs/estimators/jump", "source-beta1-qdisk"),
        ("jump, uniform px=2", "runs/estimators/p21", "source"),
        ("jump, hp enrich", "runs/estimators/hp-enrich", "source"),
        ("residual, h", "runs/estimators/residual", "source-beta1-residual-qdisk"),
        ("residual, hp enrich", "runs/ai/residual-enrich", "source"),
        ("oracle far, h", "runs/ai/oracle", "qfar"),
        ("oracle far, hp enrich", "runs/ai/oracle-enrich", "qfar"),
        ("oracle far, hp enrich-goal", "runs/ai/oracle-enrich-goal", "qfar"),
        ("oracle all, h", "runs/ai/oracle-all-h", "qfar"),
        ("oracle all, hp enrich-goal", "runs/ai/oracle-all-enrich-goal", "qfar"),
        ("efar all, hp enrich", "runs/ai/efar-all-enrich", "qefar"),
        ("GNN (gnn12.pt), hp enrich", "runs/ai/gnn12-enrich", "source"),
        ("MLP (mlp.pt), hp enrich", "runs/ai/mlp-enrich", "source"),
        ("efar far, h", "runs/ai/efar", "qefar"),
        ("efar far, hp enrich-goal", "runs/ai/efar-enrich-goal", "qefar"),
        ("efar all, h", "runs/ai/efar-all-h", "qefar"),
        ("efar all, hp enrich-goal", "runs/ai/efar-all-enrich-goal", "qefar")]


def main():
    print("| marking, refinement | dofs | phi | far r > 0.2 | circle r = 0.45 | excess TV |")
    print("|---|---|---|---|---|---|")
    for name, d, pat in RUNS:
        f = sorted(glob.glob(os.path.join(H, d, f"convergence-*{pat}*.csv")))
        if not f:
            continue
        tag = os.path.basename(f[0])[len("convergence-"):-4]
        for r in metrics(os.path.join(H, d), tag, EXACT):
            if r["dofs"] > 4e5:
                print(f"| {name} | {r['dofs'] / 1e6:.2f}M | {r['phi']:.2e} | {r['far']:.2e} | "
                      f"{r['circle']:.2e} | {r['tv']:.2f} |")


if __name__ == "__main__":
    main()
