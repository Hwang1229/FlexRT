#!/usr/bin/env python3
"""
Training data for learned estimators: random box-source problems (1-3
boxes, sizes 0.03-0.15, densities 0.5-3, beta log-uniform in [0.1, 3]),
4D, Q1 x Q1 start, solved adaptively up to max_dofs with the per-element
features, the upwind graph and the labels of ai_out=1 (rte_phase_space):
eta_goal = DWR contribution of the global scalar-flux error with phi~ of
the enriched forward solution (qoi=efar), err2 = true local error.

Marking alternates between the efar DWR itself (hp enrich-goal or h) and
the jump indicator (h), so the meshes cover what a learned estimator will
see and what it starts from. Every run goes through ../estimators/safe_run.sh.

usage (from runs/ai):  python3 gen_data.py <first> <count> [max_dofs]
  output: data/p<k>/ (ai-*.nodes, ai-*.edges, ai-*.json, run.log)
"""
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOLVER = os.path.join(HERE, "..", "..", "..", "build-release", "rte_phase_space")
SAFE = os.path.join(HERE, "..", "estimators", "safe_run.sh")
MODES = [("dwr-hp", ["estimator=dwr", "hp=1", "hp_rule=enrich-goal"]),
         ("dwr-h", ["estimator=dwr"]),
         ("jump-h", ["estimator=jump"])]


def random_boxes(rng):
    boxes = []
    n = rng.choice([1, 1, 2, 2, 3])
    while len(boxes) < n:
        w, h = rng.uniform(0.03, 0.15), rng.uniform(0.03, 0.15)
        x0, y0 = rng.uniform(0.1, 0.9 - w), rng.uniform(0.1, 0.9 - h)
        b = (x0, x0 + w, y0, y0 + h, rng.uniform(0.5, 3.0))
        if all(b[1] + 0.02 < c[0] or c[1] + 0.02 < b[0] or b[3] + 0.02 < c[2] or c[3] + 0.02 < b[2] for c in boxes):
            boxes.append(b)
    return boxes


def main():
    first, count = int(sys.argv[1]), int(sys.argv[2])
    max_dofs = sys.argv[3] if len(sys.argv) > 3 else "1e6"
    env = dict(os.environ, MEM_LIMIT_MB=os.environ.get("MEM_LIMIT_MB", "8000"))
    for k in range(first, first + count):
        rng = random.Random(1000 + k)
        boxes = random_boxes(rng)
        beta = 10 ** rng.uniform(-1, 0.477)
        mode, opts = MODES[k % len(MODES)]
        src = "/".join(":".join(f"{v:.4f}" for v in b) for b in boxes)
        d = os.path.join(HERE, "data", f"p{k:03d}")
        os.makedirs(d, exist_ok=True)
        cmd = [SAFE, "mpirun", "-np", "8", SOLVER, "case=source", f"src={src}", f"beta={beta:.4f}",
               "qoi=efar:0.001:0.001", "dwr_adjoint=global", "ai_out=1", "vtk=0", "cycles=40", "level=2",
               "max_level=9", f"max_dofs={max_dofs}", "output=."] + opts
        print(f"p{k:03d} {mode} beta={beta:.3f} src={src}", flush=True)
        with open(os.path.join(d, "run.log"), "w") as log:
            subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)


if __name__ == "__main__":
    main()
