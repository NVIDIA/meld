// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// encoded-tpch-q6.mlir on the GPU, against the plain answer on the CPU.
//
// RUN: %python %S/Inputs/lineitem-integers.py 5000 > %t.csv
// RUN: meld-run %S/encoded-tpch-q6.mlir --table tpch.lineitem=%t.csv > %t.plain
// RUN: meld-run %S/encoded-tpch-q6.mlir --target gpu --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/lineitem-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=quantity \
// RUN:   --encode tpch.lineitem.l_extendedprice=price \
// RUN:   --encode tpch.lineitem.l_discount=discount \
// RUN:   --encode tpch.lineitem.l_shipdate=shipdate > %t.encoded
// RUN: diff %t.plain %t.encoded
// RUN: meld-run %S/encoded-tpch-q6.mlir --target gpu --chunk-rows 1500 \
// RUN:   --gpu-block-size 32 --gpu-grid-size 7 --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/lineitem-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=quantity \
// RUN:   --encode tpch.lineitem.l_extendedprice=price \
// RUN:   --encode tpch.lineitem.l_discount=discount \
// RUN:   --encode tpch.lineitem.l_shipdate=shipdate > %t.fragments
// RUN: diff %t.plain %t.fragments
//
// And from encoded columns already on the card.
//
// RUN: meld-run %S/encoded-tpch-q6.mlir --target gpu --chunk-rows 1500 \
// RUN:   --device-inputs --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/lineitem-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=quantity \
// RUN:   --encode tpch.lineitem.l_extendedprice=price \
// RUN:   --encode tpch.lineitem.l_discount=discount \
// RUN:   --encode tpch.lineitem.l_shipdate=shipdate > %t.device
// RUN: diff %t.plain %t.device
