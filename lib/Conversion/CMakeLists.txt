add_mlir_library(MLIRMeldConversion
  ColumnAccess.cpp
  EmitContext.cpp
  MeldToExecutionUnit.cpp
  RowExpressionEmitter.cpp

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
