# coupling: the exchange between the fluid solver (radhydro) and the
# radiation transport solver (examples/phase_space).
#
# Everything is header only (include/coupling/{exchange,tree_map,exchange_mpi}.h)
# and needs only MPI and the hyperforest headers.
#
# Configurable both standalone
#     cmake -S coupling -B build-coupling && cmake --build build-coupling
# and as a part of the top-level project (add_subdirectory(coupling)), where
# the top-level CMakeLists has already set up the project and deal.II.

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.13.4)
  project(coupling CXX)
  enable_testing()
endif()

find_package(MPI REQUIRED COMPONENTS CXX)

set(COUPLING_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(COUPLING_HYPERFOREST_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../hyperforest/include)

# The headers, for the solvers that include them.
if(NOT TARGET coupling)
  add_library(coupling INTERFACE)
  target_include_directories(coupling INTERFACE ${COUPLING_INCLUDE_DIR}
                                             ${COUPLING_HYPERFOREST_INCLUDE_DIR})
  target_link_libraries(coupling INTERFACE MPI::MPI_CXX)
  target_compile_features(coupling INTERFACE cxx_std_17)
endif()

# The tests of the tree mapping and of the parallel exchange: plain MPI, no
# deal.II, no solver headers.
foreach(t test_tree_map test_exchange)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/mapping/${t}.cc)
    add_executable(${t} mapping/${t}.cc)
    target_link_libraries(${t} PRIVATE coupling)
    target_compile_features(${t} PRIVATE cxx_std_17)
    if(NOT MSVC)
      target_compile_options(${t} PRIVATE -Wall -Wextra)
    endif()
    foreach(np 1 2 3)
      add_test(NAME ${t}_np${np}
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:${t}>)
    endforeach()
  endif()
endforeach()
