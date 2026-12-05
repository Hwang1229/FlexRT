# hyperforest: header-only parallel forest of 2^D-trees (any D) with a
# deal.II adapter. The core (include/hyperforest/{cell,connectivity,forest}.h)
# needs only MPI and C++17; dealii.h and the tests need deal.II.
#
# Built either standalone (its own build directory, as in the separate
# hyperforest repository) or as a part of the top-level project, where
# deal.II has already been set up.

if(NOT TARGET hyperforest)
  cmake_minimum_required(VERSION 3.13.4)
  find_package(deal.II 9.5.0 HINTS $ENV{HOME}/opt/dealii-9.5.2 ${DEAL_II_DIR} REQUIRED)
  deal_ii_initialize_cached_variables()
  project(hyperforest CXX)
  enable_testing()
endif()

add_library(hyperforest INTERFACE)
target_include_directories(hyperforest INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# core test: plain MPI
find_package(MPI REQUIRED COMPONENTS CXX)
add_executable(test_forest tests/test_forest.cc)
target_link_libraries(test_forest hyperforest MPI::MPI_CXX)
target_compile_features(test_forest PRIVATE cxx_std_17)

# deal.II-based test of the adapter (reads the gmsh mesh of runs/quad_meshes)
add_executable(test_dealii tests/test_dealii.cc)
target_link_libraries(test_dealii hyperforest)
target_compile_definitions(test_dealii PRIVATE SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
deal_ii_setup_target(test_dealii)

foreach(np 1 3 4)
  add_test(NAME forest_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:test_forest>)
endforeach()
foreach(np 1 4)
  add_test(NAME dealii_np${np} COMMAND mpirun -np ${np} $<TARGET_FILE:test_dealii>)
endforeach()
