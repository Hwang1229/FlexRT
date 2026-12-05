# The six space / space-angle programs. Each one is still a single
# translation unit; the shared headers come from src/ and kernel/.
foreach(_target plane_parallel plane_parallel_phase axisymmetric
                hyper_RTE_space_adaptive_square hyper_RTE_space_angle_adaptive
                hyper_RTE_space_angle_adaptive_B)
  add_executable(${_target} ${_target}.cc)
  target_link_libraries(${_target} rte_kernel)
  deal_ii_setup_target(${_target})
endforeach()

# verification of the exact uncollided flux of the box source (case=source)
add_executable(source_exact_check source_exact_check.cc)
target_link_libraries(source_exact_check rte_kernel)
deal_ii_setup_target(source_exact_check)

# route C: the 4D / 5D phase-space solver on hyperforest
add_subdirectory(phase_space)
