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

# The JIT resolves the runtime symbols the generated code calls out of this
# process, so its own symbols have to be findable.
export_executable_symbols(meld-run)

mlir_check_all_link_libraries(meld-run)
