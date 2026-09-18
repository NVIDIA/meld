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

add_mlir_library(MLIRMeldExecution
  ${MELD_EXECUTION_SOURCES}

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
