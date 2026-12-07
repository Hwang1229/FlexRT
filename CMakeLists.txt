cmake_minimum_required(VERSION 3.13.4)

find_package(deal.II 9.5.0 REQUIRED
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} $ENV{HOME}/opt/dealii-9.5.2 $ENV{DEAL_II_DIR})
deal_ii_initialize_cached_variables()

project(adaptive_rte CXX)

# All programs in the build root, as before (build-release/<program>), so
# that the run scripts and the commands of README.md keep working.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

enable_testing()

# hyperforest: header-only library (forest of 2^D-trees) and its own tests
add_subdirectory(hyperforest)
# src: infrastructure shared by all programs (header-only)
add_subdirectory(src)
# kernel: discretization and physics shared by the programs (header-only)
add_subdirectory(kernel)
# examples: the programs
add_subdirectory(examples)
# radhydro: compressible fluid solver on hyperforest (header-only + driver)
add_subdirectory(radhydro)
# coupling: the exchange contract, the tree mapping and the coupled driver
add_subdirectory(coupling)
add_subdirectory(coupling/driver)
