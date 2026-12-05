# src: infrastructure shared by all programs, independent of the
# discretization: block sparsity patterns, the transport-sweep
# preconditioner, quadrature helpers and parallel utilities. Header-only.
add_library(rte_core INTERFACE)
target_include_directories(rte_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
