// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: nvptx
// RUN: meld-run %s --print-ptx | FileCheck %s

// Compiling a plan for a GPU needs no GPU, only LLVM's NVPTX target, so
// this runs wherever Meld builds with one. TPC-H Q6's shape: a scan, a
// filter, a projection and a sum, all of it one kernel.

// CHECK: .target sm_70
// CHECK: .address_size 64

// The unit comes out as a kernel a driver can find by name.
// CHECK: .visible .entry meld_unit_0(

// The grid-stride loop, in the registers PTX names them by.
// CHECK-DAG: mov.u32 %{{.*}}, %tid.x
// CHECK-DAG: mov.u32 %{{.*}}, %ctaid.x
// CHECK-DAG: mov.u32 %{{.*}}, %ntid.x
// CHECK-DAG: mov.u32 %{{.*}}, %nctaid.x

// The lane's row of running totals is claimed, not assigned.
// CHECK: atom.global.add.u64

// And no other kernel: the rows the lanes leave are the host's to fold.
// CHECK-NOT: .visible .entry

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "https://example.com/functions_arithmetic.yaml"
  meld.extension_urn @comparison "https://example.com/functions_comparison.yaml"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["revenue"] {
    %l = meld.named_table ["lineitem"] columns ["price", "discount"]
        : !meld.relation<f64, f64>
    %f = meld.filter %l {
    ^bb0(%price: f64, %discount: f64):
      %limit = meld.literal 6.000000e-02 : f64
      %under = meld.call @lt(%discount, %limit) : (f64, f64) -> i1
      meld.yield %under : i1
    }
    %p = meld.project %f {
    ^bb0(%price: f64, %discount: f64):
      %revenue = meld.call @multiply(%price, %discount) : (f64, f64) -> f64
      meld.yield %revenue : f64
    } : !meld.relation<f64>
    %a = meld.aggregate %p keys {
    ^bb0(%revenue: f64):
      meld.yield
    } measures {
    ^bb0(%revenue: f64):
      %s = meld.measure all @sum(%revenue) : (f64) -> !meld.nullable<f64>
      meld.yield %s : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
    meld.yield %a : !meld.relation<!meld.nullable<f64>>
  }
}
