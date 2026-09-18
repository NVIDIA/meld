add_mlir_library(MLIRMeldDialect
  MeldDialect.cpp
  MeldOps.cpp
  MeldTypes.cpp

  DEPENDS
  MLIRMeldDialectIncGen
  MLIRMeldEnumsIncGen
  MLIRMeldOpsIncGen
  MLIRMeldTypesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRControlFlowInterfaces
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  )
