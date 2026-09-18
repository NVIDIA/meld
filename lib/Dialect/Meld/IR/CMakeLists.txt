add_mlir_library(MLIRMeldDialect
  MeldAttrs.cpp
  MeldDialect.cpp
  MeldOps.cpp
  MeldTypes.cpp

  DEPENDS
  MLIRMeldAttrsIncGen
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
