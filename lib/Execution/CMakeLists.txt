add_mlir_library(MLIRMeldExecution
  ArrowTable.cpp
  JitEngine.cpp
  RunPlan.cpp
  Target.cpp

  LINK_LIBS PUBLIC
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
