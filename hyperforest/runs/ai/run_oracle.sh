#!/bin/bash
# Upper bounds for a learned ("AI") estimator: marking by the oracle DWR
# contributions of the scalar-flux error, qoi=far:<r0>:<w> (case=source,
# needs the exact flux): J(I) - J(u_h) = \int s (phi - phi_h)^2 dx with the
# cut-off s of the near field (r0 = 0.2: far field; r0 -> 0: everywhere),
# global enriched adjoint; h-refinement and hp with the enrichment prediction.
# Box source beta = 1, 8 ranks, about 6 minutes. Baselines (jump marking,
# uniform px = 2, hp enrich) in ../estimators. Then:
#   python3 ../../tools/compare_oracle.py
set -e
C=$(cd ../../../build-release && pwd)/rte_phase_space
S=$(pwd)/../estimators/safe_run.sh
export MEM_LIMIT_MB=${MEM_LIMIT_MB:-9000}
COMMON="case=source estimator=dwr dwr_adjoint=global cycles=40 level=2 max_level=9 max_dofs=5e6 output=."
run() {
  dir=$1; shift
  mkdir -p $dir
  echo "$(date +%T) $dir: $*"
  (cd $dir && $S mpirun -np 8 $C $COMMON "$@" > far.log 2>&1 < /dev/null)
}
run oracle                 qoi=far:0.2:0.05
run oracle-enrich          qoi=far:0.2:0.05 hp=1 hp_rule=enrich
run oracle-enrich-goal     qoi=far:0.2:0.05 hp=1 hp_rule=enrich-goal
run oracle-all-h           qoi=far:0.001:0.001
run oracle-all-enrich-goal qoi=far:0.001:0.001 hp=1 hp_rule=enrich-goal
