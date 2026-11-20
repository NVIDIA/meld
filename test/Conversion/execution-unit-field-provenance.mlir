// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit --mlir-use-nameloc-as-prefix \
// RUN:   | FileCheck %s
// RUN: meld-opt %s --meld-to-execution-unit --mlir-use-nameloc-as-prefix \
// RUN:   | FileCheck %s --check-prefix=PARTS
// RUN: meld-opt %s --meld-to-execution-unit --mlir-print-debuginfo \
// RUN:   | FileCheck %s --check-prefix=CHAIN
// RUN: meld-opt %s --meld-to-execution-unit --mlir-print-debuginfo \
// RUN:   --mlir-pretty-debuginfo | FileCheck %s --check-prefix=SHARED

// Reading a field and writing one say which field. One function serves
// every column of a type, so the name the plan knows a field by goes on the
// call that reads or writes it, and the parts of the read are named after
// their part inside the functions they are shared through.

// CHECK-LABEL: func.func @meld_unit_0
// CHECK: %[[LIMIT:[0-9]+]] = llvm.load %{{.*}} invariant {{.*}} -> f64
// CHECK: %[[DISCOUNT:lineitem\.l_discount]]:2 = func.call @meld_load_field_nullable_f64(

// The name follows the field through everything computed from it: the
// payload is result 0 and the flag saying whether it is NULL is result 1.
// CHECK: arith.cmpf olt, %[[DISCOUNT]]#0, %[[LIMIT]]
// CHECK: arith.xori %[[DISCOUNT]]#1

// The write is a call with nothing to name, and says which field it is for
// through its location instead.
// CHECK: call @meld_store_field_nullable_f64(%arg7, %{{[^,]*}}, %{{[^,]*}}, %[[DISCOUNT]]#0, %[[DISCOUNT]]#1)

// The buffers behind a column are named after their part in reading it,
// which is all the shared functions know: which column they are reading
// arrives as an argument, and which field that is belongs to the caller.
// PARTS-LABEL: func.func private @meld_load_payload_f64

// A constant keeps the name `arith` gives it, which says what it is; the
// part of the read that happens to need it would say less, and a name on
// its location would displace this.
// PARTS: %c2 = arith.constant 2 : index

// PARTS: %{{values[0-9_]*}} = arith.muli %arg1, %c2
// PARTS: %[[BUFFER:values[0-9_]*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr

// The value itself is the field, and the field is named where the call is,
// so the read of it is left numbered here.
// PARTS: %[[ELEMENT:[0-9]+]] = llvm.getelementptr %[[BUFFER]]
// PARTS: %[[VALUE:[0-9]+]] = llvm.load %[[ELEMENT]] : !llvm.ptr -> f64
// PARTS: return %[[VALUE]] : f64

// PARTS-LABEL: func.func private @meld_load_field_nullable_f64
// PARTS: %[[LOADED:[0-9]+]] = call @meld_load_payload_f64(
// PARTS: %{{validity[0-9_]*}} = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// PARTS: %[[ISNULL:isnull[0-9_]*]] = scf.if
// PARTS: return %[[LOADED]], %[[ISNULL]] : f64, i1

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @lt in @comparison "lt:fp64_fp64"

  meld.root names ["cheap"] {
    // CHAIN-DAG: #[[ROOT:loc[0-9]+]] = loc("{{.*}}field-provenance.mlir":[[#@LINE-1]]:3)
    %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_discount"]
        : !meld.relation<!meld.nullable<f64>>
    // CHAIN-DAG: #[[SCAN:loc[0-9]+]] = loc("{{.*}}field-provenance.mlir":[[#@LINE-2]]:17)

    %kept = meld.filter %lineitem {
    ^bb0(%discount: !meld.nullable<f64>):
      %limit = meld.literal 24.0 : f64
      %small = meld.call @lt(%discount, %limit)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      meld.yield %small : !meld.nullable<i1>
    }

    meld.yield %kept : !meld.relation<!meld.nullable<f64>>
  }
}

// A field's name hangs off the operation that named it: the scan for one
// coming in, the root for one going out, which is also why the two names
// differ for what is the same value.
// CHAIN-DAG: loc("lineitem.l_discount"(#[[SCAN]]))
// CHAIN-DAG: loc("out.cheap"(#[[ROOT]]))

// The parts of a read belong to no field, because the functions they are
// in belong to no field, so their names stand on nothing further.
// CHAIN-DAG: loc("values")
// CHAIN-DAG: loc("validity")
// CHAIN-DAG: loc("isnull")

// A shared function is emitted the first time a field happens to need it,
// so the scope in force then is that field's, and nothing inside may take
// anything from it. What is not part of the read is left where the function
// is, which is nowhere in the plan.
// SHARED-LABEL: func.func private @meld_load_payload_f64
// SHARED: arith.constant 2 : index [unknown]
// SHARED: arith.muli %arg1, %c2 : index "values"
// SHARED: return %{{.*}} : f64 [unknown]
