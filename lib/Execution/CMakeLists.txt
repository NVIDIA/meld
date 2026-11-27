set(MELD_EXECUTION_SOURCES
  AggregateCombine.cpp
  AnswerDecode.cpp
  AnswerOrdering.cpp
  ArrowTable.cpp
  BoundTable.cpp
  BuildSideTable.cpp
  ChunkReduction.cpp
  CompilationPipeline.cpp
  CpuLaunchExecutor.cpp
  EncodedColumn.cpp
  FragmentCache.cpp
  GroupTableStorage.cpp
  HashGroupTable.cpp
  JitEngine.cpp
  LiteralBuffer.cpp
  RunPlan.cpp
  Target.cpp)
set(MELD_EXECUTION_LIBS)

# Compiling for a GPU and reaching one are separate: the first needs only
# LLVM's NVPTX target, the second the driver. A file that needs neither is
# left out of the build rather than compiling to nothing.
if(MELD_ENABLE_NVPTX)
  list(APPEND MELD_EXECUTION_SOURCES PtxCompiler.cpp)
  list(APPEND MELD_EXECUTION_LIBS
    MLIRMeldNvptx
    MLIRNVVMDialect)
endif()

if(MELD_ENABLE_CUDA)
  list(APPEND MELD_EXECUTION_SOURCES CudaDevice.cpp DeviceKernels.cpp)
endif()

if(MELD_ENABLE_CUDF)
  list(APPEND MELD_EXECUTION_SOURCES CudfRunner.cpp)
endif()

add_mlir_library(MLIRMeldExecution
  ${MELD_EXECUTION_SOURCES}

  # Which files are here depends on what the build can reach, and LLVM's
  # rules otherwise insist that every file in a directory is built.
  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  ${MELD_EXECUTION_LIBS}
  MeldRuntime
  MLIRCodecDialect
  MLIRMeldCodecReader
  MLIRMeldConversion
  MLIRMeldDialect
  MLIRArithToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRControlFlowToLLVM
  MLIRExecutionEngine
  MLIRFuncInlinerExtension
  MLIRFuncToLLVM
  MLIRIR
  MLIRIndexToLLVM
  MLIRLLVMIRTransforms
  MLIRLLVMToLLVMIRTranslation
  MLIRParser
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSCFToControlFlow
  MLIRTransforms
  ${MELD_ARROW}
  ${MELD_ARROW_COMPUTE}
  )

if(MELD_ENABLE_DEVICE_RUNTIME)
  # Meld's own kernels, which are fixed rather than generated and so are
  # compiled here and carried as PTX, as the device runtime is. Not
  # relocatable: nothing is linked against them.
  set(kernels_ptx ${CMAKE_CURRENT_BINARY_DIR}/DeviceKernels.ptx)
  set(kernels_literal ${MELD_BINARY_DIR}/include/meld/Execution/DeviceKernelsPtx.inc)
  add_custom_command(
    OUTPUT ${kernels_ptx}
    COMMAND ${MELD_NVCC_EXECUTABLE}
            -x cu -std=c++${CMAKE_CXX_STANDARD} -O3 -ptx
            -arch=${MELD_DEVICE_RUNTIME_ARCH} -I${MELD_SOURCE_DIR}/include
            -o ${kernels_ptx} ${CMAKE_CURRENT_SOURCE_DIR}/DeviceKernels.cu
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/DeviceKernels.cu
            ${MELD_SOURCE_DIR}/include/meld/Runtime/Column.h
            ${MELD_SOURCE_DIR}/include/meld/Runtime/DeviceFunctions.h
            ${MELD_SOURCE_DIR}/include/meld/Runtime/Hash.h
            ${MELD_SOURCE_DIR}/include/meld/Runtime/JoinTable.h
    COMMENT "Compiling DeviceKernels for ${MELD_DEVICE_RUNTIME_ARCH}")
  add_custom_command(
    OUTPUT ${kernels_literal}
    COMMAND ${CMAKE_COMMAND} -DPTX=${kernels_ptx} -DLITERAL=${kernels_literal}
            -P ${MELD_SOURCE_DIR}/lib/Runtime/EmbedPtx.cmake
    DEPENDS ${kernels_ptx} ${MELD_SOURCE_DIR}/lib/Runtime/EmbedPtx.cmake
    COMMENT "Embedding DeviceKernels for the device")
  add_custom_target(MeldDeviceKernels DEPENDS ${kernels_literal})
  add_dependencies(obj.MLIRMeldExecution MeldDeviceKernels)
endif()

if(MELD_ENABLE_NVPTX)
  llvm_update_compile_flags(MLIRMeldExecution)
  # Respect the LLVM package's shared/static component selection. Mixing
  # a shared LLVM with static copies of its backends duplicates registries.
  if(LLVM_LINK_LLVM_DYLIB)
    llvm_config(MLIRMeldExecution USE_SHARED NVPTX)
  else()
    llvm_config(MLIRMeldExecution NVPTX)
  endif()
endif()

if(MELD_ENABLE_CUDA)
  target_include_directories(MLIRMeldExecution SYSTEM
    PRIVATE ${MELD_CUDA_INCLUDE_DIR})
  target_link_libraries(MLIRMeldExecution PUBLIC ${MELD_CUDA_DRIVER_LIBRARY})
endif()

if(MELD_ENABLE_NVJITLINK)
  target_include_directories(MLIRMeldExecution SYSTEM
    PRIVATE ${MELD_NVJITLINK_INCLUDE_DIR})
  target_link_libraries(MLIRMeldExecution PUBLIC ${MELD_NVJITLINK_LIBRARY})
endif()

if(MELD_ENABLE_CUDF)
  # libcudf's own dependencies are named but not located: it looks for
  # them beside itself and nowhere else, which is not where a wheel puts
  # them. Linking them here as well makes them the binary's dependencies
  # too, and the binary does know where they were found. --no-as-needed
  # because none of their symbols are called from Meld, only from cuDF.
  set(MELD_CUDF_LIBS cudf::cudf)
  foreach(dependency kvikio::kvikio rapids_logger::rapids_logger
                     nvcomp::nvcomp)
    if(TARGET ${dependency})
      list(APPEND MELD_CUDF_LIBS ${dependency})
    endif()
  endforeach()
  target_link_libraries(MLIRMeldExecution PUBLIC
    -Wl,--no-as-needed ${MELD_CUDF_LIBS} -Wl,--as-needed)
  # cuDF reports a failure by throwing, so the one file that calls it is
  # built with exceptions and RTTI where the rest of Meld follows LLVM in
  # having neither. A source property rather than a target one, so that it
  # lands after the flags LLVM's rules put on the target and wins.
  set_source_files_properties(CudfRunner.cpp PROPERTIES
    COMPILE_OPTIONS "-fexceptions;-frtti")
endif()
