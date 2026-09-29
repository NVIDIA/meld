# Meld's own runtime: the code a compiled plan calls into rather than
# carries. It is deliberately plain C++ with nothing of MLIR, LLVM or Arrow
# in it, so that the day it has to be compiled a second way — to bitcode to
# be inlined, or for a device — there is nothing to untangle first.
add_mlir_library(MeldRuntime
  GroupTable.cpp
  RuntimeSymbols.cpp
  )
