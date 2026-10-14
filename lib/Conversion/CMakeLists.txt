add_mlir_library(MLIRMeldConversion
  AggregateEmitter.cpp
  AggregateFold.cpp
  ColumnAccess.cpp
  EmitContext.cpp
  GroupEmitter.cpp
  MeldToExecutionUnit.cpp
  RowExpressionEmitter.cpp
  RowKeys.cpp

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
