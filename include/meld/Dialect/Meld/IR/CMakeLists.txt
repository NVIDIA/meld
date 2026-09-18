set(LLVM_TARGET_DEFINITIONS MeldEnums.td)
mlir_tablegen(MeldEnums.h.inc -gen-enum-decls)
mlir_tablegen(MeldEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRMeldEnumsIncGen)

set(LLVM_TARGET_DEFINITIONS MeldDialect.td)
mlir_tablegen(MeldDialect.h.inc -gen-dialect-decls -dialect=meld)
mlir_tablegen(MeldDialect.cpp.inc -gen-dialect-defs -dialect=meld)
add_public_tablegen_target(MLIRMeldDialectIncGen)

set(LLVM_TARGET_DEFINITIONS MeldAttrs.td)
mlir_tablegen(MeldAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=meld)
mlir_tablegen(MeldAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=meld)
add_public_tablegen_target(MLIRMeldAttrsIncGen)

set(LLVM_TARGET_DEFINITIONS MeldTypes.td)
mlir_tablegen(MeldTypes.h.inc -gen-typedef-decls -typedefs-dialect=meld)
mlir_tablegen(MeldTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=meld)
add_public_tablegen_target(MLIRMeldTypesIncGen)

set(LLVM_TARGET_DEFINITIONS MeldOps.td)
mlir_tablegen(MeldOps.h.inc -gen-op-decls)
mlir_tablegen(MeldOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRMeldOpsIncGen)
