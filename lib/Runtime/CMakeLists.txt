# Meld's own runtime: the code a compiled plan calls into rather than
# carries. It is deliberately plain C++ with nothing of MLIR, LLVM or Arrow
# in it, so that the day it has to be compiled a second way — to bitcode to
# be inlined, or for a device — there is nothing to untangle first.
add_mlir_library(MeldRuntime
  Dates.cpp
  Decimals.cpp
  DeviceRuntime.cpp
  GroupTable.cpp
  JoinTable.cpp
  RuntimeSymbols.cpp
  Strings.cpp
  )

if(MELD_ENABLE_DEVICE_RUNTIME)
  # That second way, now that it is wanted. nvcc compiles the same sources
  # to relocatable PTX, which DeviceRuntime.cpp carries into the binary as
  # strings for the driver to link against a plan at load time.
  #
  # -rdc=true is what makes the entry points callable from a module they
  # were not compiled with, which is the whole arrangement.
  #
  # One module per source rather than one for the runtime, because that is
  # what the host build is too and a source compiled two ways from two
  # lists would drift. The driver is handed all of them and resolves a
  # call to whichever has it.
  set(device_headers
    ${MELD_SOURCE_DIR}/include/meld/Runtime/Column.h
    ${MELD_SOURCE_DIR}/include/meld/Runtime/Hash.h
    ${MELD_SOURCE_DIR}/include/meld/Runtime/Status.h)

  set(device_literals)
  foreach(device_source Dates Decimals GroupTable JoinTable Strings)
    set(device_ptx ${CMAKE_CURRENT_BINARY_DIR}/${device_source}.ptx)
    set(device_literal ${MELD_BINARY_DIR}/include/meld/Runtime/${device_source}Ptx.inc)

    add_custom_command(
      OUTPUT ${device_ptx}
      COMMAND ${MELD_NVCC_EXECUTABLE}
              -x cu -std=c++${CMAKE_CXX_STANDARD} -O3 -rdc=true -ptx
              -arch=${MELD_DEVICE_RUNTIME_ARCH}
              -I ${MELD_SOURCE_DIR}/include
              -o ${device_ptx} ${CMAKE_CURRENT_SOURCE_DIR}/${device_source}.cpp
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${device_source}.cpp
              ${MELD_SOURCE_DIR}/include/meld/Runtime/${device_source}.h
              ${device_headers}
      COMMENT "Compiling ${device_source} for ${MELD_DEVICE_RUNTIME_ARCH}")

    add_custom_command(
      OUTPUT ${device_literal}
      COMMAND ${CMAKE_COMMAND} -DPTX=${device_ptx} -DLITERAL=${device_literal}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/EmbedPtx.cmake
      DEPENDS ${device_ptx} ${CMAKE_CURRENT_SOURCE_DIR}/EmbedPtx.cmake
      COMMENT "Embedding ${device_source} for the device")

    list(APPEND device_literals ${device_literal})
  endforeach()

  add_custom_target(MeldDeviceRuntime DEPENDS ${device_literals})
  add_dependencies(obj.MeldRuntime MeldDeviceRuntime)
endif()
