add_mlir_library(MLIRMeldDialect
  MeldDialect.cpp
  MeldTypes.cpp

  DEPENDS
  MLIRMeldDialectIncGen
  MLIRMeldEnumsIncGen
  MLIRMeldTypesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )
