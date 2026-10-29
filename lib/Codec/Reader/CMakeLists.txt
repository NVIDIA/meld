# Reading a row of an encoded column, for decoders and for units alike, on
# either target.
add_mlir_library(MLIRMeldCodecReader
  Reader.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRCodecDialect
  MLIRIR
  MLIRLLVMDialect
  )
