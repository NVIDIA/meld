// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// The roots of per-root-columns.mlir on a card, where a unit reaches its
// columns through a table of pointers built per launch. Each root is given
// the columns it was compiled to read, in its own order, out of the one
// table bound for all of them.
// RUN: meld-run %S/per-root-columns.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %S/per-root-columns.mlir

// Fragmented, which is where a card's cache sees the columns. The
// third root reads both columns and so finds what the first two put there,
// in the positions it reads them in rather than the ones they were copied
// for.
// RUN: meld-run %S/per-root-columns.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --print-fragment-cache | FileCheck %s --check-prefix=CACHED

// Ten rows in fragments of three is four fragments. What a card holds is buffers
// rather than columns: l_extendedprice has no NULLs and so goes over as
// one buffer a fragment, and l_quantity has one and goes over as two, its
// values and the bitmap saying which of them are there. So the first root
// copies four and the second eight, and the third root, which reads both
// columns, copies none of the twelve.
// CACHED: fragment columns on the GPU: 12 hits, 12 misses, 0 dropped
