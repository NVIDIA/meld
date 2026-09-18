add_llvm_executable(meld-run meld-run.cpp)

llvm_update_compile_flags(meld-run)
target_link_libraries(meld-run
  PRIVATE
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRParser
  MLIRSupport
  )

mlir_check_all_link_libraries(meld-run)
