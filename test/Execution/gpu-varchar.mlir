// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// Strings on the GPU: their offsets and bytes copied to the card and
// compared there, a fragment's offsets starting at its first row, and
// string literals read out of the buffer the card is handed, and matched
// by the runtime's device half.
//
// RUN: meld-run %S/varchar-filter.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s --check-prefix=FILTER
// RUN: meld-run %S/varchar-filter.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s --check-prefix=FILTER
// RUN: meld-run %S/varchar-literal.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s --check-prefix=LITERAL
// RUN: meld-run %S/varchar-like.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.orders=%S/Inputs/orders-comments.csv | FileCheck %s --check-prefix=LIKE
// RUN: meld-run %S/varchar-substring.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.customer=%S/Inputs/customer-phones.csv | FileCheck %s --check-prefix=SUBSTRING

// FILTER: ----
// FILTER: keys:
// FILTER: 22
// FILTER: rows:
// FILTER: 5

// LITERAL: ----
// LITERAL: listed:
// LITERAL: 11
// LITERAL: in_range:
// LITERAL: 10

// LIKE: special_requests:
// LIKE: 1027
// LIKE: promo:
// LIKE: 40
// LIKE: brass:
// LIKE: 520
// LIKE: green:
// LIKE: 64
// LIKE: one_between:
// LIKE: 128
// LIKE: any_between:
// LIKE: 384

// SUBSTRING: country:
// SUBSTRING: 135
// SUBSTRING: by_character:
// SUBSTRING: 64
// SUBSTRING: from_end:
// SUBSTRING: 1
// SUBSTRING: at_zero:
// SUBSTRING: 161
// SUBSTRING: backwards:
// SUBSTRING: 129
// SUBSTRING: rest:
// SUBSTRING: 4
// SUBSTRING: past_end:
// SUBSTRING: 160
