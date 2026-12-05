# kernel: discretization and physics shared by the programs: spherical
# harmonics, the 1D S_N reference, test cases and exact solutions.
# Header-only.
add_library(rte_kernel INTERFACE)
target_include_directories(rte_kernel INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rte_kernel INTERFACE rte_core)
