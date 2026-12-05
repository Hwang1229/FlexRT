#!/bin/bash
# The computable counterpart of run_oracle.sh: qoi=efar:<r0>:<w> replaces the
# exact flux by phi~ of the enriched forward solution (degrees px + 1,
# ps + 1, forward sweeps of the element problems). Same cases, 8 ranks,
# about 8 minutes. Then: python3 ../../tools/compare_oracle.py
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
run efar                 qoi=efar:0.2:0.05
run efar-enrich-goal     qoi=efar:0.2:0.05 hp=1 hp_rule=enrich-goal
run efar-all-h           qoi=efar:0.001:0.001
run efar-all-enrich-goal qoi=efar:0.001:0.001 hp=1 hp_rule=enrich-goal
