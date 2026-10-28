add_llvm_executable(meld-codec meld-codec.cpp)

llvm_update_compile_flags(meld-codec)
target_link_libraries(meld-codec
  PRIVATE
  MeldDecoderCompiler
  )

mlir_check_all_link_libraries(meld-codec)
