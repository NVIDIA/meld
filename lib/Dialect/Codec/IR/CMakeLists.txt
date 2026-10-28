add_mlir_library(MLIRCodecDialect
  CodecDialect.cpp
  CodecOps.cpp
  CodecTypes.cpp

  DEPENDS
  MLIRCodecDialectIncGen
  MLIRCodecOpsIncGen
  MLIRCodecTypesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  )
