# radhydro: compressible fluid solver on hyperforest.
#
# Header-only library (radhydro) + one driver (radhydro_fluid). It needs
# only hyperforest and MPI; deal.II is not used here, so that a coupling
# driver can instantiate the fluid solver next to the radiation solver.

if(NOT TARGET hyperforest)
  message(FATAL_ERROR "radhydro: hyperforest must be added first")
endif()
if(NOT TARGET MPI::MPI_CXX)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()

add_library(radhydro INTERFACE)
target_include_directories(radhydro INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
# the coupling contract (coupling/exchange.h) used by the coupling layer
target_include_directories(radhydro INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/../coupling/include)
target_link_libraries(radhydro INTERFACE hyperforest MPI::MPI_CXX)
target_compile_features(radhydro INTERFACE cxx_std_17)

add_executable(radhydro_fluid src/radhydro_fluid.cc)
target_link_libraries(radhydro_fluid radhydro)

add_executable(debug_rhs src/debug_rhs.cc)
target_link_libraries(debug_rhs radhydro)

# short self tests of the laser deposition, the flux limited conduction and
# the ionizing EOS (radhydro/driver/radhydro_selftest.cc)
add_executable(radhydro_selftest driver/radhydro_selftest.cc)
target_link_libraries(radhydro_selftest radhydro)
