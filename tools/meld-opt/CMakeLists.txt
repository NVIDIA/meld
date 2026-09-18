add_llvm_executable(meld-opt meld-opt.cpp)

llvm_update_compile_flags(meld-opt)
target_link_libraries(meld-opt
  PRIVATE
  MLIRMeldConversion
  MLIRMeldDialect
  MLIROptLib
  )

mlir_check_all_link_libraries(meld-opt)
