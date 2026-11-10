add_mlir_library(MLIRMeldConversion
  AggregateEmitter.cpp
  AggregateFold.cpp
  ColumnAccess.cpp
  EmitContext.cpp
  GroupEmitter.cpp
  GroupTableKind.cpp
  MeasureLayout.cpp
  MeldToExecutionUnit.cpp
  RowExpressionEmitter.cpp
  RowKeys.cpp
  StringExpressions.cpp

  LINK_LIBS PUBLIC
  MLIRMeldDialect
  MLIRCodecDialect
  MLIRMeldCodecReader
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRPass
  MLIRSCFDialect
  MLIRNVVMDialect
  MLIRSupport
  )
