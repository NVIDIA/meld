# Meld's own runtime: the code a compiled plan calls into rather than
# carries. It is deliberately plain C++ with nothing of MLIR, LLVM or Arrow
# in it, so that the day it has to be compiled a second way — to bitcode to
# be inlined, or for a device — there is nothing to untangle first.
add_mlir_library(MeldRuntime
  DeviceRuntime.cpp
  GroupTable.cpp
  RuntimeSymbols.cpp
  )

if(MELD_ENABLE_DEVICE_RUNTIME)
  # That second way, now that it is wanted. nvcc compiles the same source
  # to relocatable PTX, which DeviceRuntime.cpp carries into the binary as
  # a string for the driver to link against a plan at load time.
  #
  # -rdc=true is what makes the entry points callable from a module they
  # were not compiled with, which is the whole arrangement.
  set(device_ptx ${CMAKE_CURRENT_BINARY_DIR}/GroupTable.ptx)
  set(device_literal ${MELD_BINARY_DIR}/include/meld/Runtime/GroupTablePtx.inc)

  add_custom_command(
    OUTPUT ${device_ptx}
    COMMAND ${MELD_NVCC_EXECUTABLE}
            -x cu -std=c++${CMAKE_CXX_STANDARD} -O3 -rdc=true -ptx
            -arch=${MELD_DEVICE_RUNTIME_ARCH}
            -I ${MELD_SOURCE_DIR}/include
            -o ${device_ptx} ${CMAKE_CURRENT_SOURCE_DIR}/GroupTable.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/GroupTable.cpp
            ${MELD_SOURCE_DIR}/include/meld/Runtime/GroupTable.h
            ${MELD_SOURCE_DIR}/include/meld/Runtime/Column.h
            ${MELD_SOURCE_DIR}/include/meld/Runtime/Hash.h
            ${MELD_SOURCE_DIR}/include/meld/Runtime/Status.h
    COMMENT "Compiling Meld's runtime for ${MELD_DEVICE_RUNTIME_ARCH}")

  add_custom_command(
    OUTPUT ${device_literal}
    COMMAND ${CMAKE_COMMAND} -DPTX=${device_ptx} -DLITERAL=${device_literal}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/EmbedPtx.cmake
    DEPENDS ${device_ptx} ${CMAKE_CURRENT_SOURCE_DIR}/EmbedPtx.cmake
    COMMENT "Embedding Meld's device runtime")

  add_custom_target(MeldDeviceRuntime DEPENDS ${device_literal})
  add_dependencies(obj.MeldRuntime MeldDeviceRuntime)
endif()
