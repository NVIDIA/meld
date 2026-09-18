set(MELD_EXECUTION_SOURCES
  ArrowTable.cpp
  JitEngine.cpp
  RunPlan.cpp
  Target.cpp)
set(MELD_EXECUTION_LIBS)

# Compiling for a GPU and reaching one are separate: the first needs only
# LLVM's NVPTX target, the second the driver. A file that needs neither is
# left out of the build rather than compiling to nothing.
if(MELD_ENABLE_NVPTX)
  list(APPEND MELD_EXECUTION_SOURCES PtxCompiler.cpp)
  list(APPEND MELD_EXECUTION_LIBS
    MLIRNVVMDialect
    MLIRNVVMToLLVMIRTranslation)
endif()

if(MELD_ENABLE_CUDA)
  list(APPEND MELD_EXECUTION_SOURCES CudaDevice.cpp)
endif()

add_mlir_library(MLIRMeldExecution
  ${MELD_EXECUTION_SOURCES}

  # Which files are here depends on what the build can reach, and LLVM's
  # rules otherwise insist that every file in a directory is built.
  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  ${MELD_EXECUTION_LIBS}
  MLIRMeldConversion
  MLIRMeldDialect
  MLIRArithToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRControlFlowToLLVM
  MLIRExecutionEngine
  MLIRFuncToLLVM
  MLIRIR
  MLIRIndexToLLVM
  MLIRLLVMToLLVMIRTranslation
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSCFToControlFlow
  Arrow::arrow_shared
  )

if(MELD_ENABLE_NVPTX)
  llvm_update_compile_flags(MLIRMeldExecution)
  target_link_libraries(MLIRMeldExecution PUBLIC ${MELD_NVPTX_LIBS})
endif()

if(MELD_ENABLE_CUDA)
  target_include_directories(MLIRMeldExecution SYSTEM
    PRIVATE ${MELD_CUDA_INCLUDE_DIR})
  target_link_libraries(MLIRMeldExecution PUBLIC ${MELD_CUDA_DRIVER_LIBRARY})
endif()
