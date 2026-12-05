#!/bin/bash
# hp comparison at equal dofs (4D, 8 MPI ranks): h-only Q1 x Q1 (p11/),
# uniform px=2 ps=1 h-adaptive (p21/), hp (hp/: jump split, smoothness test
# sigma_d < 0.5, angular degree lowered where negligible) and the "p first"
# variant (hp-pfirst/: hp_smooth=1e9, always raise the degree before
# splitting), on the searchlight and on the box source beta = 1 (ray
# effects); and the direction-split diagnostics of the Q1 runs (split/).
# Run from this directory; logs <dir>/<case>.log.
set -e
C=$(cd ../../../build-release && pwd)/rte_phase_space
NP=${NP:-8}
run() { dir=$1; name=$2; shift 2; mkdir -p $dir; (cd $dir && mpirun -np $NP $C "$@" output=. > $name.log 2>&1); }
run p11       sl  cycles=10 level=2 max_level=9
run p21       sl  cycles=9  level=2 max_level=9 px=2 ps=1
run hp        sl  cycles=13 level=2 max_level=9 hp=1
run hp-pfirst sl  cycles=12 level=2 max_level=9 hp=1 hp_smooth=1e9
run p11       src case=source cycles=10 level=2 max_level=9
run p21       src case=source cycles=9  level=2 max_level=9 px=2 ps=1
run hp        src case=source cycles=16 level=2 max_level=9 hp=1
run hp-pfirst src case=source cycles=20 level=2 max_level=9 hp=1 hp_smooth=1e9
run split     src case=source split_out=1 cycles=8 level=2 max_level=9
run split     sl  split_out=1 cycles=8 level=2 max_level=9
