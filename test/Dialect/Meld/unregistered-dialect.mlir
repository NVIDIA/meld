// Meld's driver registers only the dialects Meld uses, so an op from any other
// dialect is an error rather than something that silently round-trips.

// RUN: not meld-opt %s 2>&1 | FileCheck %s

// CHECK: error: Dialect `func' not found for custom op 'func.func'
// CHECK: note: Registered dialects: builtin, meld
func.func @from_another_dialect() {
  return
}
