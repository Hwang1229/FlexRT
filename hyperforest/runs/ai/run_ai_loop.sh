#!/bin/bash
# Closed-loop test of a learned estimator (estimator=external): the box
# source beta = 1 (not in the training set), marking by the network,
# hp with the enrichment prediction; compare with residual / efar marking
# (residual-enrich, efar-all-enrich): python3 ../../tools/compare_oracle.py
# usage: ./run_ai_loop.sh <model.pt> <dir>
set -e
C=$(cd ../../../build-release && pwd)/rte_phase_space
S=$(pwd)/../estimators/safe_run.sh
M=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
G=$(cd ../../tools && pwd)/ai_gnn.py
export MEM_LIMIT_MB=${MEM_LIMIT_MB:-8000}
mkdir -p "$2"
cd "$2" && $S mpirun -np 8 $C case=source estimator=external "ai_cmd=python3 $G predict $M" hp=1 hp_rule=enrich \
  cycles=40 level=2 max_level=9 max_dofs=5e6 output=. > far.log 2>&1 < /dev/null
grep 'stop\|peak' far.log
