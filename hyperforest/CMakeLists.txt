cmake_minimum_required(VERSION 3.13.4)

# hyperforest: header-only parallel forest of 2^D-trees (any D) with a
# deal.II adapter. The core (include/hyperforest/{cell,connectivity,forest}.h)
# needs only MPI and C++17; dealii.h and the examples need deal.II.

find_package(deal.II 9.5.0 HINTS $ENV{HOME}/opt/dealii-9.5.2 ${DEAL_II_DIR} REQUIRED)
deal_ii_initialize_cached_variables()
project(hyperforest CXX)

add_library(hyperforest INTERFACE)
target_include_directories(hyperforest INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# core test: plain MPI
find_package(MPI REQUIRED COMPONENTS CXX)
add_executable(test_forest tests/test_forest.cc)
target_link_libraries(test_forest hyperforest MPI::MPI_CXX)
target_compile_features(test_forest PRIVATE cxx_std_17)

# deal.II-based tests and examples
foreach(target test_dealii rte_phase_space)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/${target}.cc)
    add_executable(${target} tests/${target}.cc)
  elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/examples/${target}.cc)
    add_executable(${target} examples/${target}.cc)
  else()
    continue()
  endif()
  target_link_libraries(${target} hyperforest)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  target_compile_definitions(${target} PRIVATE SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  deal_ii_setup_target(${target})
endforeach()

enable_testing()
foreach(np 1 3 4)
  add_test(NAME forest_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:test_forest>)
endforeach()
foreach(np 1 4)
  add_test(NAME dealii_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:test_dealii>)
endforeach()
# exactness of the phase-space DG solver on nonconforming meshes (random
# refinement / coarsening): the nodal error must be at round-off level
foreach(spec "linear;distorted:0.25" "equilibrium;square_with_hole")
  list(GET spec 0 mode)
  list(GET spec 1 mesh)
  if(mesh STREQUAL "square_with_hole")
    set(mesh ${CMAKE_CURRENT_SOURCE_DIR}/../runs/quad_meshes/square_with_hole.msh)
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
    set(mesh ${CMAKE_CURRENT_SOURCE_DIR}/../runs/quad_meshes/square_with_hole.msh)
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
