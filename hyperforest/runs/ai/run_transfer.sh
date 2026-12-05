#!/bin/bash
# Transfer test of the learned estimators to a case outside the training
# family: the 4D searchlight (boundary beam, no volume source), hp enrich,
# marking by residual / efar / the MLP / the GNN. 8 ranks, a few minutes.
set -e
C=$(cd ../../../build-release && pwd)/rte_phase_space
S=$(pwd)/../estimators/safe_run.sh
G=$(cd ../../tools && pwd)/ai_gnn.py
M=$(pwd)/models
export MEM_LIMIT_MB=${MEM_LIMIT_MB:-8000}
COMMON="hp=1 hp_rule=enrich cycles=40 level=2 max_level=9 max_dofs=5e6 vtk=0 output=."
run() {
  dir=$1; shift
  mkdir -p $dir
  echo "$(date +%T) $dir: $*"
  (cd $dir && $S mpirun -np 8 $C $COMMON "$@" > run.log 2>&1 < /dev/null)
}
run sl-residual estimator=residual
run sl-efar     estimator=dwr qoi=efar:0.001:0.001 dwr_adjoint=global
run sl-mlp      estimator=external "ai_cmd=python3 $G predict $M/mlp.pt"
run sl-gnn      estimator=external "ai_cmd=python3 $G predict $M/gnn12.pt"
