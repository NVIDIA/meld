set(LLVM_TARGET_DEFINITIONS CodecDialect.td)
mlir_tablegen(CodecDialect.h.inc -gen-dialect-decls -dialect=codec)
mlir_tablegen(CodecDialect.cpp.inc -gen-dialect-defs -dialect=codec)
add_public_tablegen_target(MLIRCodecDialectIncGen)

set(LLVM_TARGET_DEFINITIONS CodecTypes.td)
mlir_tablegen(CodecTypes.h.inc -gen-typedef-decls -typedefs-dialect=codec)
mlir_tablegen(CodecTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=codec)
add_public_tablegen_target(MLIRCodecTypesIncGen)

set(LLVM_TARGET_DEFINITIONS CodecOps.td)
mlir_tablegen(CodecOps.h.inc -gen-op-decls)
mlir_tablegen(CodecOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRCodecOpsIncGen)
