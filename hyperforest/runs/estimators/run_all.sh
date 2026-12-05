#!/bin/bash
# A posteriori estimators and hp decision rules at equal dofs (4D, 8 MPI
# ranks; README section 4, "后验估计子：在哪里加密、怎么加密").
#   cases: searchlight with the detector disk:0.85:0.6:0.05 in the beam (sl),
#          box source beta = 1 with the detector disk:0.93:0.633:0.04 at
#          r = 0.45 (src) and with the ring 0.45 +- 0.04 around it (ring)
#   where (h, Q1 x Q1): jump (default), residual, dwr with local / global
#          enriched adjoint
#   how:   uniform px=2 ps=1 (p21), hp with the modal rule (hp-modal) and
#          with the enrichment prediction (hp-enrich), both again with DWR
#          marking (dwr-hp-modal, dwr-hp-enrich = enrich-goal)
#   diag:  jump marking up to 1.5M dofs with the per element indicators and
#          true errors (est_out=1) and the global enriched adjoint
# Every run stops before a refinement would exceed max_dofs and runs under
# safe_run.sh (memory watchdog: the machine has no swap; a run without a
# dof cap once exhausted the memory). Run from this directory (about 15 min);
# logs <dir>/<case>.log. Then:
#   python3 ../../tools/plot_estimators.py . ../../../runs/ray_effect/exact/phi_exact_2d_beta1.csv
set -e
C=$(cd ../../../build-release && pwd)/rte_phase_space
NP=${NP:-8}
S=$(pwd)/safe_run.sh
export MEM_LIMIT_MB=${MEM_LIMIT_MB:-9000}
COMMON="cycles=40 level=2 max_level=9"
MAXD=${MAXD:-5e6}
qoi() {
  case $1 in
    sl)   echo "qoi=disk:0.85:0.6:0.05" ;;
    src)  echo "case=source qoi=disk:0.93:0.633:0.04" ;;
    ring) echo "case=source qoi=ring:0.45:0.04" ;;
  esac
}
run() {
  dir=$1; name=$2; shift 2
  mkdir -p $dir
  echo "$(date +%T) $dir/$name: $*"
  (cd $dir && $S mpirun -np $NP $C $(qoi $name) "$@" $COMMON output=. > $name.log 2>&1 < /dev/null)
}
for c in sl src ring; do
  run jump      $c max_dofs=$MAXD
  run dwr       $c max_dofs=$MAXD estimator=dwr dwr_adjoint=global
done
for c in sl src; do
  run residual      $c max_dofs=$MAXD estimator=residual
  run dwr-local     $c max_dofs=$MAXD estimator=dwr
  run p21           $c max_dofs=$MAXD px=2 ps=1
  run hp-modal      $c max_dofs=$MAXD hp=1
  run hp-enrich     $c max_dofs=$MAXD hp=1 hp_rule=enrich
  run dwr-hp-modal  $c max_dofs=$MAXD hp=1 estimator=dwr dwr_adjoint=global
  run dwr-hp-enrich $c max_dofs=$MAXD hp=1 hp_rule=enrich-goal estimator=dwr dwr_adjoint=global
  run diag          $c max_dofs=1.5e6 est_out=1 dwr_adjoint=global
done
echo "$(date +%T) done"
