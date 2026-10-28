add_mlir_library(MLIRMeldNvptx
  Nvptx.cpp

  # Components, so that a libLLVM.so build links them from it.
  LINK_COMPONENTS
  NVPTXCodeGen
  NVPTXDesc
  NVPTXInfo

  LINK_LIBS PUBLIC
  MLIRBuiltinToLLVMIRTranslation
  MLIRExecutionEngineUtils
  MLIRIR
  MLIRLLVMDialect
  MLIRLLVMToLLVMIRTranslation
  MLIRNVVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  )
llvm_update_compile_flags(MLIRMeldNvptx)
