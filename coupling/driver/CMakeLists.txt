# coupling/driver: the coupled radiation-hydrodynamics driver.
#
# radhydro_transport includes examples/phase_space/rte_phase_space.cc with
# its main() renamed (the transport solver is a template class in a .cc
# file), so the driver needs the include directory of that file and the
# deal.II setup of the other programs of examples/.
#
# The include directories of radhydro and of the coupling contract are
# added explicitly instead of linking the INTERFACE libraries: those
# declare cxx_std_17, while deal.II 9.5 declares cxx_std_14 and its bundled
# boost uses std::unary_function, which C++17 removed. The headers of
# radhydro and of coupling/exchange.h use no C++17-only construct, so the
# driver is compiled as C++14 like every other program that includes
# deal.II. If radhydro ever needs C++17, this target has to move the
# transport solver into its own translation unit.
# the imported target MPI::MPI_CXX is directory scoped: find it here too
find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(radhydro_transport radhydro_transport.cc)
target_link_libraries(radhydro_transport hyperforest rte_kernel MPI::MPI_CXX)
deal_ii_setup_target(radhydro_transport)
set_target_properties(radhydro_transport PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED ON)
target_include_directories(radhydro_transport PRIVATE
  ${PROJECT_SOURCE_DIR}/examples/phase_space
  ${PROJECT_SOURCE_DIR}/radhydro/include
  ${PROJECT_SOURCE_DIR}/coupling/include)

# radhydro_fld: the same coupled driver with the multi-group flux-limited
# diffusion radiation model (radhydro/fld.h) instead of the Sn transport
# solver. It includes neither rte_phase_space.cc nor any deal.II header
# (the fluid solver, the coupling contract, the material field and the FLD
# module are plain MPI / C++17 headers), so it needs no deal.II setup; the
# include directories are added explicitly, as for radhydro_transport.
add_executable(radhydro_fld radhydro_fld.cc)
target_link_libraries(radhydro_fld hyperforest rte_kernel MPI::MPI_CXX)
target_include_directories(radhydro_fld PRIVATE
  ${PROJECT_SOURCE_DIR}/radhydro/include
  ${PROJECT_SOURCE_DIR}/coupling/include)
set_target_properties(radhydro_fld PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
