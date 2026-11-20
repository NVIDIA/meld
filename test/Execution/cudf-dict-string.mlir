// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// Codes through cuDF's kernels, which compare them as the integers they
// are, like every other backend: the encoding is nothing cuDF is told
// about. What it answers with is codes, and the strings they stand for are
// read off afterwards, the same dictionary and the same strings.
//
// RUN: meld-run %S/filter-dict-string.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s

// A string the plan compares against is encoded here too, before cuDF sees
// it, so what reaches the kernel is a code against a code. The rows are the
// five the other backends keep.
//
// RUN: meld-run %S/filter-dict-string-literal.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict \
// RUN:   | FileCheck %s --check-prefix=LITERAL

// LITERAL:      price:
// LITERAL:      50,
// LITERAL-NEXT: 30,
// LITERAL-NEXT: 10,
// LITERAL-NEXT: 20,
// LITERAL-NEXT: 60

// Nothing bound to the domain the string belongs to, and no code to
// compare against: the same refusal as on the other backends.
//
// RUN: not meld-run %S/filter-dict-string-unbound.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNBOUND

// UNBOUND: error: no dictionary bound to domain 'returnflag'

// The one thing the other backends do with codes and cuDF will not: order
// by them. They order the answer, which has been decoded by then, and cuDF
// orders the rows while they are still its own columns and still codes.
//
// RUN: not meld-run %S/sort-dict-string.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ORDER

// ORDER: error: cuDF orders by column 0 while it still holds codes

// CHECK: flag: string not null

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N"
