set(LLVM_TARGET_DEFINITIONS MeldDialect.td)
mlir_tablegen(MeldDialect.h.inc -gen-dialect-decls -dialect=meld)
mlir_tablegen(MeldDialect.cpp.inc -gen-dialect-defs -dialect=meld)
add_public_tablegen_target(MLIRMeldDialectIncGen)
