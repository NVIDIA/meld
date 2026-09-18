add_mlir_library(MLIRMeldExecution
  ArrowTable.cpp

  LINK_LIBS PUBLIC
  MLIRMeldDialect
  MLIRIR
  Arrow::arrow_shared
  )
