add_mlir_library(MLIRMeldDialect
  MeldDialect.cpp

  DEPENDS
  MLIRMeldDialectIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )
