#!/bin/bash
# Ray-effect benchmark (case=source): isotropic box source Q = 1 on
# [0.4375, 0.5625]^2, vacuum walls, sigma_s = 0, beta = 1 and 1e-3.
# Routes A (space-angle adaptive, space-only with fixed angular level L =
# S_N-like), B (angular tree per spatial cell) and C (hyperforest phase-space
# AMR). Run from this directory; outputs go to routeA/, routeB/, routeC/.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
A=$ROOT/build-release/hyper_RTE_space_angle_adaptive
B=$ROOT/build-release/hyper_RTE_space_angle_adaptive_B
C=$ROOT/hyperforest/build-release/rte_phase_space
NP=${NP:-8}
mkdir -p routeA routeB routeC exact

for beta in 1 0.001; do
  $ROOT/build-release/source_exact_check grid 2 $beta 256 exact/phi_exact_2d_beta$beta.csv

  (cd routeA
   $A space-angle case=source beta=$beta cycles=9 > space-angle-beta$beta.log
   for L in 1 2 3 4; do
     n=$((10 - L)); [ $L -eq 4 ] && n=5
     $A space-only case=source beta=$beta level=$L cycles=$n > space-only-L$L-beta$beta.log
   done)

  (cd routeB
   $B space-angle case=source beta=$beta cycles=10 > space-angle-beta$beta.log
   for L in 1 2 3 4; do
     n=$((10 - L)); [ $L -eq 4 ] && n=5
     $B space-only case=source beta=$beta level=$L cycles=$n > space-only-L$L-beta$beta.log
   done)

  mpirun -np $NP $C case=source beta=$beta cycles=10 level=2 max_level=9 output=routeC \
    > routeC/adaptive-beta$beta.log
done
