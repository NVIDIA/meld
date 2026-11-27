cmake_minimum_required(VERSION 3.22)

project(meld
  VERSION 0.1.0
  DESCRIPTION "A modular JIT compiler and execution runtime for data analytics"
  LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to build with")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# Only MeldDecoderCompiler, for an engine to build into itself; needs no Arrow.
option(MELD_CODEC_ONLY "Build only MeldDecoderCompiler" OFF)

if(NOT MELD_CODEC_ONLY)
# Arrow is the format Meld reads and writes: the runtime hands the compiled
# code Arrow buffers, and hands back buffers that are valid Arrow again.
#
# Arrow comes first because both it and LLVM import zstd's CMake targets, and
# the two disagree about which of them to define. Whichever runs second finds
# some of the set already there and refuses to continue, and only Arrow's
# order leaves a set LLVM is content with.
find_package(Arrow REQUIRED CONFIG)
message(STATUS "Using ArrowConfig.cmake in ${Arrow_DIR}")

# Arrow's compute kernels are a library of their own beside it, out of the
# same installation. They are the engineered primitives DESIGN.md §7.5 says
# to call rather than synthesize, and the sort behind ORDER BY is the first
# of them Meld asks for.
find_package(ArrowCompute REQUIRED CONFIG)
message(STATUS "Using ArrowComputeConfig.cmake in ${ArrowCompute_DIR}")

# Arrow's archives rather than its shared libraries, for a Meld that a host
# with an Arrow of its own is going to load: what is linked from an archive
# can be kept inside the library that links it, and what is linked from a
# shared library is looked up wherever the host says. Everything that links
# Arrow names it through these two, since a program with one of each has two
# Arrows.
option(MELD_ARROW_STATIC "Link Arrow's archives rather than its shared libraries" OFF)
if(MELD_ARROW_STATIC)
  # Arrow's allocator, which its archive calls and its CMake package does
  # not name. A distribution may ship it without the unversioned name.
  find_library(MELD_ARROW_MIMALLOC_LIBRARY
    NAMES mimalloc libmimalloc.so.3 libmimalloc.so.2
    DOC "Path to the mimalloc that Arrow's archive was built against")
  if(MELD_ARROW_MIMALLOC_LIBRARY)
    set_property(TARGET Arrow::arrow_static APPEND PROPERTY
      INTERFACE_LINK_LIBRARIES ${MELD_ARROW_MIMALLOC_LIBRARY})
  endif()
  set(MELD_ARROW Arrow::arrow_static)
  set(MELD_ARROW_COMPUTE ArrowCompute::arrow_compute_static)
else()
  set(MELD_ARROW Arrow::arrow_shared)
  set(MELD_ARROW_COMPUTE ArrowCompute::arrow_compute_shared)
endif()
message(STATUS "Linking Arrow's archives: ${MELD_ARROW_STATIC}")
endif()

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# Add LLVM's executable and library rules place their output in these, which
# default to unset for an out-of-tree project and then scatter binaries across
# the build tree. A single bin/ and lib/ is what the test harness looks in.
set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)

# HandleLLVMOptions leaves the C++ standard alone but does reset warning and
# exception flags, so the project's own options come after it.
add_compile_options(-Wall -Wextra)

# SYSTEM, because LLVM's headers (21 and later) are not warning-clean under
# C++20 with GCC and their diagnostics would otherwise bury Meld's own.
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS})
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/include")
include_directories("${CMAKE_CURRENT_BINARY_DIR}/include")
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

set(MELD_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(MELD_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})

#===-----------------------------------------------------------------------===#
# GPU support
#===-----------------------------------------------------------------------===#
#
# Three kinds of machine have to build and pass their tests: one with no GPU,
# one with a GPU but no cuDF, and one with both. So each layer is a separate
# option, defaulting to whether it can be found, and the code behind it is
# compiled out when it is off rather than failing at link or at run time.
#
# Generating PTX needs only LLVM's NVPTX target, which is always built, so a
# machine with no GPU at all can still compile a plan for one and have its
# tests check the result. Running that PTX needs the driver, which is what
# MELD_ENABLE_CUDA stands for.

include(CMakeDependentOption)

llvm_map_components_to_libnames(MELD_NVPTX_LIBS NVPTX)
if(MELD_NVPTX_LIBS)
  set(MELD_NVPTX_FOUND ON)
else()
  set(MELD_NVPTX_FOUND OFF)
endif()

option(MELD_ENABLE_NVPTX "Compile plans to PTX for NVIDIA GPUs"
  ${MELD_NVPTX_FOUND})

if(MELD_CODEC_ONLY)
  if(NOT MELD_ENABLE_NVPTX)
    message(FATAL_ERROR "MeldDecoderCompiler needs LLVM's NVPTX target")
  endif()
  add_subdirectory(include/meld/Dialect/Codec)
  add_subdirectory(lib/Dialect/Codec)
  add_subdirectory(lib/Target)
  add_subdirectory(lib/Codec)
  return()
endif()

# The driver API, and not the CUDA runtime: Meld loads PTX and launches it
# itself, so libcuda is the whole dependency and nvcc is not needed to build
# or ptxas to run.
find_library(MELD_CUDA_DRIVER_LIBRARY
  NAMES cuda
  HINTS ${CUDAToolkit_ROOT} /usr/local/cuda
  PATH_SUFFIXES lib64 lib64/stubs targets/x86_64-linux/lib lib/x86_64-linux-gnu
  DOC "Path to the CUDA driver library")
find_path(MELD_CUDA_INCLUDE_DIR
  NAMES cuda.h
  HINTS ${CUDAToolkit_ROOT} /usr/local/cuda
  PATH_SUFFIXES include targets/x86_64-linux/include
  DOC "Path to the CUDA driver headers")

cmake_dependent_option(MELD_ENABLE_CUDA "Run compiled plans on NVIDIA GPUs"
  ON "MELD_ENABLE_NVPTX;MELD_CUDA_DRIVER_LIBRARY;MELD_CUDA_INCLUDE_DIR" OFF)

# ...with one exception, which is the runtime. Code a plan calls rather than
# carries has to be on the card too, and the card cannot be sent C++. So the
# runtime is compiled a second time, to relocatable PTX, and the driver's own
# linker resolves the call when the plan is loaded.
#
# Compiling it is what nvcc is for, and it is a build-time dependency only:
# what ships is PTX inside the binary, and the machine that runs it still
# needs nothing but the driver. A build without nvcc simply has no grouping
# on the GPU, which the lowering then says rather than discovering at load.
find_program(MELD_NVCC_EXECUTABLE
  NAMES nvcc
  HINTS ${CUDAToolkit_ROOT} /usr/local/cuda
  PATH_SUFFIXES bin
  DOC "Path to nvcc, which compiles Meld's runtime for the device")

# The floor the toolkit sets, which is above the one the table needs. A slot
# is claimed by one thread and filled in before another may read it, and a
# thread that finds one mid-claim waits for it; a warp before Volta ran in
# lockstep and would deadlock on that wait. CUDA 13 dropped every
# architecture below Turing, so the question does not arise.
set(MELD_DEVICE_RUNTIME_ARCH "compute_75" CACHE STRING
  "The virtual architecture Meld's device runtime is compiled for")

cmake_dependent_option(MELD_ENABLE_DEVICE_RUNTIME
  "Compile Meld's runtime for the GPU as well as the host"
  ON "MELD_ENABLE_CUDA;MELD_NVCC_EXECUTABLE" OFF)

# nvcc writes PTX of its own toolkit's version, and the driver assembles
# PTX only up to the version of the toolkit it shipped with: a driver older
# than nvcc refuses the runtime. nvJitLink is the toolkit's own assembler
# and linker as a library, so with it the PTX is assembled where it was
# written and the driver is handed a finished image, which any driver of
# the same major version loads. It is looked for in nvcc's toolkit and
# nowhere else, since another toolkit's would refuse newer PTX just as the
# driver does. Without it, the driver links as before.
if(MELD_NVCC_EXECUTABLE)
  get_filename_component(MELD_NVCC_ROOT "${MELD_NVCC_EXECUTABLE}" DIRECTORY)
  get_filename_component(MELD_NVCC_ROOT "${MELD_NVCC_ROOT}" DIRECTORY)
  find_library(MELD_NVJITLINK_LIBRARY
    NAMES nvJitLink
    HINTS ${MELD_NVCC_ROOT}
    PATH_SUFFIXES lib64 lib targets/x86_64-linux/lib targets/sbsa-linux/lib
    NO_DEFAULT_PATH
    DOC "Path to nvJitLink, from the toolkit of MELD_NVCC_EXECUTABLE")
  find_path(MELD_NVJITLINK_INCLUDE_DIR
    NAMES nvJitLink.h
    HINTS ${MELD_NVCC_ROOT}
    PATH_SUFFIXES include targets/x86_64-linux/include targets/sbsa-linux/include
    NO_DEFAULT_PATH
    DOC "Path to nvJitLink's header, from the toolkit of MELD_NVCC_EXECUTABLE")
endif()

cmake_dependent_option(MELD_ENABLE_NVJITLINK
  "Assemble PTX for the GPU with nvcc's toolkit rather than the driver"
  ON "MELD_ENABLE_DEVICE_RUNTIME;MELD_NVJITLINK_LIBRARY;MELD_NVJITLINK_INCLUDE_DIR" OFF)

# cuDF's config file expects the targets it was built against to be there
# already and does not go looking for them, so they are found first. None
# of this is required: a build that cannot find them simply has no cuDF
# backend.
foreach(dependency CCCL nvtx3 rapids_logger rmm bs_thread_pool kvikio nvcomp)
  find_package(${dependency} CONFIG QUIET)
endforeach()
find_package(cudf CONFIG QUIET)

cmake_dependent_option(MELD_ENABLE_CUDF "Run relations through cuDF's kernels"
  ON "MELD_ENABLE_CUDA;cudf_FOUND;rmm_FOUND" OFF)

if(MELD_ENABLE_CUDF)
  # cuDF is most easily had as a Python wheel, which puts its libraries
  # where the loader does not look and leaves them not pointing at each
  # other. Recording where they were found is what makes a binary built
  # against them runnable without a wrapper setting LD_LIBRARY_PATH.
  foreach(dependency cudf::cudf kvikio::kvikio rapids_logger::rapids_logger
                     nvcomp::nvcomp)
    if(NOT TARGET ${dependency})
      continue()
    endif()
    get_target_property(location ${dependency} IMPORTED_LOCATION_RELWITHDEBINFO)
    if(NOT location)
      get_target_property(location ${dependency} IMPORTED_LOCATION_RELEASE)
    endif()
    if(NOT location)
      get_target_property(location ${dependency} IMPORTED_LOCATION)
    endif()
    if(location)
      get_filename_component(directory "${location}" DIRECTORY)
      list(APPEND CMAKE_BUILD_RPATH "${directory}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES CMAKE_BUILD_RPATH)

  # And recorded the old way, because the new way is not inherited: it is
  # libcudf that cannot find libkvikio, not Meld, and a RUNPATH on Meld's
  # binaries would never be consulted for it.
  string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--disable-new-dtags")
  string(APPEND CMAKE_SHARED_LINKER_FLAGS " -Wl,--disable-new-dtags")
endif()

message(STATUS "Compiling plans to PTX: ${MELD_ENABLE_NVPTX}")
message(STATUS "Running plans on a GPU: ${MELD_ENABLE_CUDA}")
message(STATUS "Meld's runtime on a GPU: ${MELD_ENABLE_DEVICE_RUNTIME}")
message(STATUS "Assembling PTX with nvJitLink: ${MELD_ENABLE_NVJITLINK}")
message(STATUS "Running relations through cuDF: ${MELD_ENABLE_CUDF}")

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/include/meld/Config.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/meld/Config.h)

add_subdirectory(include/meld)
add_subdirectory(lib)
add_subdirectory(plugins)
add_subdirectory(tools)

# Off for an engine that builds Meld into itself and has no lit to run the
# tests with.
option(MELD_INCLUDE_TESTS "Configure Meld's lit tests" ON)
if(MELD_INCLUDE_TESTS)
  add_subdirectory(test)
endif()

#===-----------------------------------------------------------------------===#
# Applications
#===-----------------------------------------------------------------------===#
#
# Programs built on Meld rather than part of it, each with its own
# dependencies. Nothing above this line knows they exist: they are last so
# that they may use anything Meld exports, and optional so that a build
# that does not want their dependencies does not go looking for them.
#
# The directory being gone is not an error, so that deleting it is a way to
# be rid of them and this is the whole of what Meld says about them.

option(MELD_BUILD_APPS "Build the applications that ship beside Meld" ON)

if(MELD_BUILD_APPS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/apps/CMakeLists.txt)
  add_subdirectory(apps)
endif()
