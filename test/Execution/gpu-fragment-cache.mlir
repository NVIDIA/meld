// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// What a card holds, over the two roots of fragment-cache.mlir: the same
// two queries, and the same rows asked for twice.
//
// A column goes over the bus once. In fragments of two rows there
// are five buffers to a root — the chunk's own, which the fragment at row
// zero is a window on, and the four laid out in host memory for the rest —
// so the first root copies five over and the second finds all five there.
// A launch of the second root reads a card it has put nothing on.
// RUN: meld-run %S/fragment-cache.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 2 --print-fragment-cache | FileCheck %s

// Uncut, the table is one chunk and the column one buffer, so the second
// root's launch is a kernel over memory that was already there.
// RUN: meld-run %S/fragment-cache.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --print-fragment-cache | FileCheck %s --check-prefix=WHOLE
// WHOLE: fragment columns on the GPU: 1 hits, 1 misses, 0 dropped

// A card told to keep nothing copies every column over for every launch.
// RUN: meld-run %S/fragment-cache.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 2 --gpu-fragment-cache-bytes 0 \
// RUN:   --print-fragment-cache | FileCheck %s --check-prefix=NOTHING
// NOTHING: fragment columns on the GPU: 0 hits, 10 misses, 10 dropped, 0 of 0 bytes held

// The rows a card answers with are the rows the CPU answers with, found
// memory or copied memory alike. A projection keeps every row and the
// fragments are laid down in order, so the order is part of the answer
// here as it is in multi-fragment.mlir.
// CHECK: price: double not null
// CHECK: 100
// CHECK: 200
// CHECK: 50
// CHECK: 70
// CHECK: 30
// CHECK: 10
// CHECK: 5
// CHECK: 20
// CHECK: 40
// CHECK: 60

// The report comes after the rows, because it is a report of running.
// CHECK: fragment columns on the GPU: 5 hits, 5 misses, 0 dropped
