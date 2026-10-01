add_mlir_library(MLIRMeldConversion
  EmitContext.cpp
  MeldToExecutionUnit.cpp

  LINK_LIBS PUBLIC
  MLIRMeldDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRPass
  MLIRSCFDialect
  MLIRNVVMDialect
  MLIRSupport
  )
