set(MELD_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)

# Out of tree there is no llvm-lit target to build, and FileCheck, count and
# not are already-installed binaries rather than targets to depend on. Both
# come from the LLVM installation MLIRConfig.cmake pointed at.
#
# AddLLVM.cmake declares LLVM_EXTERNAL_LIT as an empty cache entry and then
# defaults it to a build-tree llvm-lit that an out-of-tree project never
# builds, so the search below writes to its own variable and fills the cache
# entry in only when the user has not already chosen a lit.
find_program(MELD_LIT_EXECUTABLE
  NAMES llvm-lit lit lit.py
  HINTS ${LLVM_TOOLS_BINARY_DIR}
  DOC "Path to the lit test driver")

if("${LLVM_EXTERNAL_LIT}" STREQUAL "")
  if(NOT MELD_LIT_EXECUTABLE)
    message(FATAL_ERROR
      "lit was not found in ${LLVM_TOOLS_BINARY_DIR} or on PATH. Install it, "
      "or pass -DLLVM_EXTERNAL_LIT=/path/to/lit.")
  endif()
  set(LLVM_EXTERNAL_LIT "${MELD_LIT_EXECUTABLE}" CACHE STRING
    "Command used to spawn lit" FORCE)
endif()
message(STATUS "Using lit at ${LLVM_EXTERNAL_LIT}")

# lit.site.cfg.py is Python, where CMake's ON and OFF are not names.
llvm_canonicalize_cmake_booleans(
  MELD_ENABLE_NVPTX
  MELD_ENABLE_CUDA
  MELD_ENABLE_CUDF)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

set(MELD_TEST_DEPENDS meld-opt meld-run)
if(MELD_ENABLE_NVPTX)
  list(APPEND MELD_TEST_DEPENDS meld-codec)
endif()

add_lit_testsuite(check-meld "Running the Meld regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${MELD_TEST_DEPENDS}
  )
set_target_properties(check-meld PROPERTIES FOLDER "Tests")
