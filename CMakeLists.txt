cmake_minimum_required(VERSION 3.13.4)

find_package(deal.II 9.5.0 REQUIRED
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} $ENV{HOME}/opt/dealii-9.5.2 $ENV{DEAL_II_DIR})
deal_ii_initialize_cached_variables()

project(adaptive_rte CXX)

foreach(_target plane_parallel plane_parallel_phase axisymmetric hyper_RTE_space_adaptive_square hyper_RTE_space_angle_adaptive hyper_RTE_space_angle_adaptive_B)
  add_executable(${_target} ${_target}.cc)
  deal_ii_setup_target(${_target})
endforeach()

# verification of the exact uncollided flux of the box source (case=source)
add_executable(source_exact_check tools/source_exact_check.cc)
deal_ii_setup_target(source_exact_check)
