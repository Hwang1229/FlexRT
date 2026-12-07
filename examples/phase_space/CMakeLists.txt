# Route C: the 4D / 5D phase-space DG solver on the hyperforest library
# (rte_phase_space.cc) with optics (rte_optics.h, rte_brdf.h).
add_executable(rte_phase_space rte_phase_space.cc)
target_link_libraries(rte_phase_space hyperforest rte_kernel)
deal_ii_setup_target(rte_phase_space)
# the coupling with the fluid solver (radhydro): coupling/include holds the
# contract header of the exchange (coupling/exchange.h), which the material
# grid of the transport solver (kernel/include/rte/rte_material_grid.h) uses
target_include_directories(rte_phase_space PRIVATE ${PROJECT_SOURCE_DIR}/coupling/include)

# the coupling driver: the transport solver of the coupling layer, called
# in-process once per fluid step (rte_coupling_driver.cc includes
# rte_phase_space.cc with its main() renamed)
add_executable(rte_coupling_driver rte_coupling_driver.cc)
target_link_libraries(rte_coupling_driver hyperforest rte_kernel)
deal_ii_setup_target(rte_coupling_driver)
target_include_directories(rte_coupling_driver PRIVATE ${PROJECT_SOURCE_DIR}/coupling/include)

# gmsh meshes of the repository
set(RTE_MESH_DIR ${PROJECT_SOURCE_DIR}/runs/quad_meshes)

# exactness of the phase-space DG solver on nonconforming meshes (random
# refinement / coarsening): the nodal error must be at round-off level
foreach(spec "linear;distorted:0.25" "equilibrium;square_with_hole")
  list(GET spec 0 mode)
  list(GET spec 1 mesh)
  if(mesh STREQUAL "square_with_hole")
    set(mesh ${RTE_MESH_DIR}/square_with_hole.msh)
  endif()
  add_test(NAME rte_${mode}_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
           mode=${mode} mesh=${mesh} cycles=3 level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(rte_${mode}_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|Exception")
endforeach()
add_test(NAME rte_equilibrium_5d_np4 COMMAND mpirun -np 4 $<TARGET_FILE:rte_phase_space>
         mode=equilibrium dim=3 phase=f2 cycles=3 level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(rte_equilibrium_5d_np4 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|Exception")
# optics: graded index + specular / Fresnel walls + Fresnel interface
# (manufactured solution, round-off), thermal equilibrium across Fresnel
# interfaces and walls (I = n^2 I_b, round-off), I = 1 with diffuse and
# directionally diffuse (BRDF) walls (round-off), 4D and 5D
foreach(spec "mms;2;square;3" "mms;2;layers:2;3" "mms;3;layers:2;4" "fresnel-eq;2;layers:2;3" "fresnel-eq;3;layers:2;4" "diffuse-eq;2;square;3" "diffuse-eq;3;square;4" "brdf-eq;2;square;3" "brdf-eq;3;square;4")
  list(GET spec 0 kase)
  list(GET spec 1 dim)
  list(GET spec 2 mesh)
  list(GET spec 3 np)
  string(REPLACE ":" "" mtag ${mesh})
  add_test(NAME optics_${kase}_${dim}d_${mtag}_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:rte_phase_space>
           case=${kase} dim=${dim} mesh=${mesh} cycles=3 level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(optics_${kase}_${dim}d_${mtag}_np${np} PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|e-1[0-1] *[0-9.]+$|Exception")
endforeach()
# coarse space for light trapped between mirrors (coarse=mirror): exact
# equilibria with mirror pairs, a Fresnel interface, diffuse walls and
# scattering in the coarse solves, random refinement (round-off)
foreach(spec "fresnel-eq;2;layers:2;3;0:f1,1:f1.2,2:s1,3:s1" "fresnel-eq;3;layers:2;4;0:f1,1:f1.2,2:s1,3:s1,4:s1,5:s1" "diffuse-eq;2;square;3;0:d0.5,1:d0.3,2:s1,3:s1" "diffuse-eq;3;square;4;0:d0.5,1:d0.3,2:s1,3:s1,4:d0.2,5:d0.9")
  list(GET spec 0 kase)
  list(GET spec 1 dim)
  list(GET spec 2 mesh)
  list(GET spec 3 np)
  list(GET spec 4 walls)
  add_test(NAME optics_mirror_${kase}_${dim}d_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:rte_phase_space>
           case=${kase} dim=${dim} mesh=${mesh} walls=${walls} coarse=mirror cycles=3 level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(optics_mirror_${kase}_${dim}d_np${np} PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|e-1[0-1] *[0-9.]+$|Exception")
endforeach()
# higher polynomial degrees (px = space, ps = angle): the exactly
# representable cases must stay exact; mms adds quadratic terms in angle
# (ps >= 2) and space (px >= 2)
foreach(spec "mms;2;square;3;1;2" "mms;2;layers:2;3;2;2" "mms;3;layers:2;4;1;2" "fresnel-eq;2;layers:2;3;1;2" "diffuse-eq;2;square;3;1;2" "brdf-eq;2;square;3;1;2" "diffuse-eq;3;square;4;2;1")
  list(GET spec 0 kase)
  list(GET spec 1 dim)
  list(GET spec 2 mesh)
  list(GET spec 3 np)
  list(GET spec 4 px)
  list(GET spec 5 ps)
  string(REPLACE ":" "" mtag ${mesh})
  add_test(NAME degree_${kase}_${dim}d_${mtag}_p${px}${ps}_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:rte_phase_space>
           case=${kase} dim=${dim} mesh=${mesh} px=${px} ps=${ps} cycles=3 level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(degree_${kase}_${dim}d_${mtag}_p${px}${ps}_np${np} PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|e-1[0-1] *[0-9.]+$|Exception")
endforeach()
add_test(NAME degree_equilibrium_p12_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         mode=equilibrium ps=2 cycles=3 level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(degree_equilibrium_p12_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|e-1[0-1] *[0-9.]+$|Exception")
# per-element degrees (degrees=random: px in {1, 2}, ps in {ps_min .. 2} per
# element, redrawn for 30% of the elements every cycle): the exactly
# representable cases stay exact on nonconforming meshes with faces between
# different degrees, and the h / p transfer must be exact (checked after
# every refinement); I = 1 also with piecewise constant angular elements
# (ps = 0)
foreach(spec "linear;2;distorted:0.25;3;1;3" "equilibrium;2;square_with_hole;4;0;2" "equilibrium;3;square;4;0;3"
             "mms;2;layers:2;3;1;3" "mms;3;layers:2;4;1;2" "diffuse-eq;2;square;3;0;3" "fresnel-eq;2;layers:2;3;0;3"
             "brdf-eq;2;square;4;0;3")
  list(GET spec 0 kase)
  list(GET spec 1 dim)
  list(GET spec 2 mesh)
  list(GET spec 3 np)
  list(GET spec 4 psmin)
  list(GET spec 5 cycles)
  string(REPLACE ":" "" mtag ${mesh})
  if(mesh STREQUAL "square_with_hole")
    set(mesh ${RTE_MESH_DIR}/square_with_hole.msh)
  endif()
  if(kase STREQUAL "linear" OR kase STREQUAL "equilibrium")
    set(sel mode=${kase})
  else()
    set(sel case=${kase})
  endif()
  set(name hp_random_${kase}_${dim}d_${mtag}_ps${psmin}_np${np})
  add_test(NAME ${name} COMMAND mpirun -np ${np} $<TARGET_FILE:rte_phase_space> ${sel} dim=${dim} mesh=${mesh}
           degrees=random ps_min=${psmin} phase=$<IF:$<STREQUAL:${dim},3>,f2,iso> cycles=${cycles} level=1 tol=1e-14
           output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(${name} PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|e-1[0-1] *[0-9.]+$|Exception")
endforeach()
# hp adaptivity (hp=1): the adaptive loop with h and p refinement, p
# coarsening, transfer and weighted repartitioning runs on 3 and 4 ranks
foreach(spec "source;3" "searchlight;4")
  list(GET spec 0 kase)
  list(GET spec 1 np)
  add_test(NAME hp_adaptive_${kase}_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:rte_phase_space> case=${kase}
           hp=1 cycles=5 level=2 output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(hp_adaptive_${kase}_np${np} PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
endforeach()
# a posteriori estimators (estimator=residual|dwr, qoi=, dwr_adjoint=,
# hp_rule=enrich|enrich-goal): with the exact solution in every local space
# (mode=linear, ps >= 1) the residual and the DWR contributions vanish, the
# element problems of the enrichment prediction (px + 1, ps + 1, children)
# reproduce u_h and, with uniform degrees, the element adjoint problem
# reproduces z_h; the discrete duality j.u_h = z_h.b holds (an exception
# otherwise). Also with cycles in the flow graph (distorted mesh), random
# degrees, both QoI weights and the local / global enriched adjoint. The
# adaptive loops with DWR marking and the enrichment hp decisions run through.
foreach(spec "distorted;3;mesh=distorted:0.25 qoi=disk:0.5:0.5:0.2 dwr_adjoint=global cycles=2"
             "random;4;degrees=random ps_min=1 qoi=ring:0.3:0.1 dwr_adjoint=global cycles=3"
             "p22;2;px=2 ps=2 qoi=disk:0.5:0.5:0.2 cycles=2")
  list(GET spec 0 name)
  list(GET spec 1 np)
  list(GET spec 2 opts)
  separate_arguments(opts)
  add_test(NAME estimators_linear_${name}_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:rte_phase_space> mode=linear
           estimator=dwr hp_rule=enrich ${opts} level=1 tol=1e-14 output=${CMAKE_BINARY_DIR}/test-output)
  set_tests_properties(estimators_linear_${name}_np${np} PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
endforeach()
add_test(NAME estimators_source_dwr_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space> case=source estimator=dwr
         qoi=disk:0.93:0.633:0.04 dwr_adjoint=global hp=1 hp_rule=enrich-goal cycles=4 level=2
         output=${CMAKE_BINARY_DIR}/test-output)
add_test(NAME estimators_searchlight_residual_np4 COMMAND mpirun -np 4 $<TARGET_FILE:rte_phase_space> estimator=residual
         hp=1 hp_rule=enrich est_out=1 cycles=4 level=2 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(estimators_source_dwr_np3 estimators_searchlight_residual_np4 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")

# the three-factor phase space X x S x N (phase_space3.h): the header and
# its own tests (the tree numbering, the faces, the boxes, the basis and
# the transfer)
add_executable(test_phase_space3 test_phase_space3.cc)
target_link_libraries(test_phase_space3 hyperforest rte_kernel)
deal_ii_setup_target(test_phase_space3)
add_test(NAME phase_space3_np1 COMMAND mpirun -np 1 $<TARGET_FILE:test_phase_space3>)
set_tests_properties(phase_space3_np1 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
add_test(NAME phase_space3_np3 COMMAND mpirun -np 3 $<TARGET_FILE:test_phase_space3>)
set_tests_properties(phase_space3_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")

# the frequency axis of route C (dn = 1): the three-factor phase space X x S
# x N (the frequency boxes are log-uniform in nu). The coefficients do not
# depend on the frequency yet: every frequency box must reproduce the
# two-factor phase space. The solver checks it itself (the relative L2 error
# and the maximal nodal error of every box against a two-factor run) and
# fails if they differ.
# the exactly representable case: the nodal error must be at round-off
add_test(NAME phase_space_nu_linear_np2 COMMAND mpirun -np 2 $<TARGET_FILE:rte_phase_space>
         mode=linear dn=1 nnu=2 pn=0 nu=0.5:4 cycles=1 level=1 tol=1e-14
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_linear_np2 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|Exception")
# the searchlight (no scattering, no optics): the errors of every frequency
# box (the table of the run) and of the two-factor reference
add_test(NAME phase_space_nu_searchlight_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=searchlight dn=1 nnu=2 pn=0 cycles=1 level=1 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_searchlight_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the two-factor reference of the run above (the numbers to compare)
add_test(NAME phase_space_nu_searchlight_ref_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=searchlight cycles=1 level=1 tol=1e-12 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_searchlight_ref_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")

# the frequency axis of route C with pn > 0 (the frequency factor of degree
# pn > 0): the frequency axis of the plain faces uses its own rule (the
# degree of the frequency factor), and the coupling path (the specular
# walls) must use it as well.
# the exactly representable case (mode=linear, no wall): the nodal error
# must be at round-off level
add_test(NAME phase_space_nu_linear_pn1_np2 COMMAND mpirun -np 2 $<TARGET_FILE:rte_phase_space>
         mode=linear dn=1 nnu=2 pn=1 nu=0.5:4 cycles=1 level=1 tol=1e-14
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_linear_pn1_np2 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|Exception")
# the coupling path (a specular wall): the reflection couples the elements
# of the wall face (face_couplings) and the frequency axis of the coupling
# points has its own rule. With walls no reference is built in (the linear
# solution does not satisfy the wall condition), so the test watches the
# exceptions (the coupling target outside the ghost layer) and the run.
add_test(NAME phase_space_nu_linear_wall_pn1_np2 COMMAND mpirun -np 2 $<TARGET_FILE:rte_phase_space>
         mode=linear dn=1 nnu=2 pn=1 nu=0.5:4 walls=2:s1 cycles=1 level=1 tol=1e-14
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_linear_wall_pn1_np2 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|Exception")
# the same with pn = 0 (the frequency factor of degree 0): it separates the
# problems of the frequency rule from the problems of the coupling path
add_test(NAME phase_space_nu_linear_wall_pn0_np2 COMMAND mpirun -np 2 $<TARGET_FILE:rte_phase_space>
         mode=linear dn=1 nnu=2 pn=0 nu=0.5:4 walls=2:s1 cycles=1 level=1 tol=1e-14
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_linear_wall_pn0_np2 PROPERTIES FAIL_REGULAR_EXPRESSION "e-0[0-9] *[0-9.]+$|Exception")
# the searchlight with a specular wall (the coupling path): the errors of
# the frequency boxes are not built in (a wall has no reference), so the
# test watches the exceptions and the run
add_test(NAME phase_space_nu_searchlight_wall_pn1_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=searchlight dn=1 nnu=2 pn=1 nu=0.5:4 walls=2:s1 cycles=1 level=1 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_searchlight_wall_pn1_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the same with pn = 0 (the frequency factor of degree 0)
add_test(NAME phase_space_nu_searchlight_wall_pn0_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=searchlight dn=1 nnu=2 pn=0 nu=0.5:4 walls=2:s1 cycles=1 level=1 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_searchlight_wall_pn0_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the mirror box (the searchlight in a box with a specular wall): the exact
# solution (the rays reflected by the wall) is known, so the solver compares
# every frequency box with the two-factor phase space: the boxes must agree
# with each other and with the reference (the relative L2 error of every
# box, the table of the run). These two tests fail as long as the coupling
# path does not carry the measure of the frequency factor (dnu): the wall is
# then weighted by 1 / dnu and the boxes disagree with each other and with
# the two-factor reference (the same failure with pn = 0 and pn = 1)
add_test(NAME phase_space_nu_mirror_box_pn1_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=mirror-box dn=1 nnu=2 pn=1 nu=0.5:4 walls=2:s1 cycles=1 level=2 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_mirror_box_pn1_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the same with pn = 0 (the frequency factor of degree 0)
add_test(NAME phase_space_nu_mirror_box_pn0_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=mirror-box dn=1 nnu=2 pn=0 nu=0.5:4 walls=2:s1 cycles=1 level=2 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_mirror_box_pn0_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")

# the frequency axis with coefficients that depend on the frequency (route C):
# the extinction of the frequency axis (nu_beta: one value per piece of the
# axis, the pieces are the frequency boxes or the intervals between the
# kinks nu_breaks) and the kinks themselves. The solver compares the net loss
# of every frequency box with the two-factor phase space (the same
# coefficients, the pieces of the axis integrated one by one) and fails if
# they differ by more than 1e-10.
# one constant extinction per frequency box: the net loss of every box must
# reproduce the two-factor phase space with that extinction
add_test(NAME phase_space_nu_slab_np2 COMMAND mpirun -np 2 $<TARGET_FILE:rte_phase_space>
         case=nu-slab dn=1 nnu=2 nu=0.5:4 nu_beta=0.5:2.0 cycles=1 level=1 mesh=layers:8
         tol=1e-14 vtk=0 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_slab_np2 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# a kink inside the frequency box (the pieces of the axis are integrated one
# by one)
add_test(NAME phase_space_nu_slab_break_np2 COMMAND mpirun -np 2 $<TARGET_FILE:rte_phase_space>
         case=nu-slab dn=1 nnu=1 nu=0.5:4 nu_breaks=1.4142135623730951 nu_beta=0.5:2.0 cycles=1
         level=1 mesh=layers:8 tol=1e-14 vtk=0 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_slab_break_np2 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the multi-frequency mode of case=ec-slab (one table per frequency box:
# ec_dir, ec_meta): the net loss of the first and of the last frequency box
# must reproduce the two-factor phase space with the table of the box
add_test(NAME phase_space_nu_ec_slab_np4 COMMAND mpirun -np 4 $<TARGET_FILE:rte_phase_space>
         case=ec-slab dn=1 pn=0 mesh=layers:4 level=1 px=1 ps=1 uniform=1 cycles=1 max_level=1 vtk=0
         tol=1e-14 coarse=none walls=0:s0.8,1:s0.8,2:s1,3:s1
         ec_dir=${PROJECT_SOURCE_DIR}/hyperforest/runs/ec_slab/tables
         ec_meta=${PROJECT_SOURCE_DIR}/hyperforest/runs/ec_slab/meta.json
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_ec_slab_np4 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the solve per frequency box (dn = 1): the frequency boxes are independent
# blocks of the operator (the frequency axis has no transport coupling), so
# every box is solved on its own, with its own Krylov basis and its own
# convergence test, and the mirror coarse space is built and released with
# the box (the coarse basis is constant in the frequency inside a tree, so
# the coarse operator of a box is block diagonal in the frequency).
# the mirror coarse space with the frequency axis: the boxes must reproduce
# each other and the two-factor phase space
add_test(NAME phase_space_nu_mirror_coarse_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=mirror-box dn=1 nnu=2 pn=0 walls=0:s1,1:s1 coarse=mirror cycles=1 level=2 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_mirror_coarse_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the solve per box with more boxes than ranks (the boxes are distributed
# over the ranks, the ranks that own no cell of a box do no work): the net
# loss of every box must reproduce the two-factor phase space with the same
# coefficients
add_test(NAME phase_space_nu_box_solve_np4 COMMAND mpirun -np 4 $<TARGET_FILE:rte_phase_space>
         case=nu-slab dn=1 nnu=4 pn=0 nu=0.5:4 nu_beta=0.5:1:1.5:2 cycles=1 level=1 mesh=layers:8
         tol=1e-14 vtk=0 output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_box_solve_np4 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the mirror coarse space with the coefficients of the frequency axis
# (case=ec-slab): the coarse space is built with every box and released with
# it (only one coarse operator in memory at a time) and the boxes must
# reproduce the two-factor phase space with the table of their box. The
# convergence test of the box solve is global: the ranks that own no cell of
# a box take part in the collectives of the box solve.
add_test(NAME phase_space_nu_mirror_coarse_ec_slab_np4 COMMAND mpirun -np 4 $<TARGET_FILE:rte_phase_space>
         case=ec-slab dn=1 pn=0 mesh=layers:4 level=1 px=1 ps=1 uniform=1 cycles=1 max_level=1 vtk=0
         tol=1e-14 coarse=mirror walls=0:s0.8,1:s0.8,2:s1,3:s1
         ec_dir=${PROJECT_SOURCE_DIR}/hyperforest/runs/ec_slab/tables
         ec_meta=${PROJECT_SOURCE_DIR}/hyperforest/runs/ec_slab/meta.json
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_mirror_coarse_ec_slab_np4 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")
# the mirror coarse space with more frequency boxes than the existing test:
# the geometry of the coarse space (the coarse boxes, the couplings between
# them, the groups of the mirror images and the sweep order) is the same for
# every frequency box, so it is computed once and reused; only the values of
# the Galerkin operator and their LU are computed with the box. The boxes
# must reproduce each other and the two-factor phase space.
add_test(NAME phase_space_nu_mirror_coarse_nnu4_np3 COMMAND mpirun -np 3 $<TARGET_FILE:rte_phase_space>
         case=mirror-box dn=1 nnu=4 pn=0 walls=0:s1,1:s1 coarse=mirror cycles=1 level=2 tol=1e-12
         output=${CMAKE_BINARY_DIR}/test-output)
set_tests_properties(phase_space_nu_mirror_coarse_nnu4_np3 PROPERTIES FAIL_REGULAR_EXPRESSION "Exception")

