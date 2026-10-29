add_llvm_executable(meld-opt meld-opt.cpp)

llvm_update_compile_flags(meld-opt)
target_link_libraries(meld-opt
  PRIVATE
  MLIRCodecDialect
  MLIRFuncInlinerExtension
  MLIRLLVMIRTransforms
  MLIRMeldConversion
  MLIRMeldDialect
  MLIROptLib
  MLIRTransforms
  )

# After them, not among them: these archives call into the libraries above
# and nothing calls into them, so they go last and leave LLVM's own order
# alone.
target_link_libraries(meld-opt
  PRIVATE
  MeldBuiltinLowering
  )

if(MELD_ENABLE_NVPTX)
  target_link_libraries(meld-opt PRIVATE MeldDecoderCompiler)
endif()

mlir_check_all_link_libraries(meld-opt)
