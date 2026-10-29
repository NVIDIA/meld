add_subdirectory(Reader)

if(NOT MELD_ENABLE_NVPTX)
  return()
endif()

# The sources a compiled kernel depends on, hashed into compilerIdentity().
file(GLOB MELD_CODEC_IDENTITY_INPUTS CONFIGURE_DEPENDS
  ${MELD_SOURCE_DIR}/include/meld/Codec/*.h
  ${MELD_SOURCE_DIR}/include/meld/Dialect/Codec/IR/*.td
  ${MELD_SOURCE_DIR}/include/meld/Target/*.h
  ${MELD_SOURCE_DIR}/lib/Codec/*.cpp
  ${MELD_SOURCE_DIR}/lib/Codec/Reader/*.cpp
  ${MELD_SOURCE_DIR}/lib/Dialect/Codec/IR/*.cpp
  ${MELD_SOURCE_DIR}/lib/Target/*.cpp)
list(SORT MELD_CODEC_IDENTITY_INPUTS)
set(MELD_CODEC_IDENTITY_HEADER ${CMAKE_CURRENT_BINARY_DIR}/CodecIdentity.inc)
add_custom_command(
  OUTPUT ${MELD_CODEC_IDENTITY_HEADER}
  COMMAND ${CMAKE_COMMAND} "-DINPUTS=${MELD_CODEC_IDENTITY_INPUTS}"
          "-DOUT=${MELD_CODEC_IDENTITY_HEADER}"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/CodecIdentity.cmake
  DEPENDS ${MELD_CODEC_IDENTITY_INPUTS} ${CMAKE_CURRENT_SOURCE_DIR}/CodecIdentity.cmake
  COMMENT "Hashing MeldDecoderCompiler's sources into its compiler identity"
  VERBATIM)
add_custom_target(MeldDecoderCompilerIdentity DEPENDS ${MELD_CODEC_IDENTITY_HEADER})
include_directories(${CMAKE_CURRENT_BINARY_DIR})

add_mlir_library(MeldDecoderCompiler
  Decoder.cpp
  DecoderCompiler.cpp

  DEPENDS
  MeldDecoderCompilerIdentity

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRArithToLLVM
  MLIRCodecDialect
  MLIRControlFlowToLLVM
  MLIRFuncDialect
  MLIRFuncToLLVM
  MLIRLLVMDialect
  MLIRMeldCodecReader
  MLIRMeldNvptx
  MLIRNVVMDialect
  MLIRParser
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSCFDialect
  MLIRSCFToControlFlow
  MLIRTransforms
  )
set_source_files_properties(DecoderCompiler.cpp PROPERTIES
  COMPILE_DEFINITIONS MELD_VERSION_STRING="${PROJECT_VERSION}")

# DecoderCompiler.h needs no MLIR or LLVM headers.
target_include_directories(MeldDecoderCompiler
  INTERFACE $<BUILD_INTERFACE:${MELD_SOURCE_DIR}/include>)
