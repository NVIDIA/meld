// The operations that take these attributes come later, so they are exercised
// where an attribute can stand alone: on the module.

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: cast_failure
module @cast_failure attributes {meld.probe = [
  // CHECK-SAME: #meld.cast_failure<error>, #meld.cast_failure<return_null>
  #meld.cast_failure<error>, #meld.cast_failure<return_null>
]} {}
