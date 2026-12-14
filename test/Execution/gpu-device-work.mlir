// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// Every step of a run on the card goes through the runner that is set, in
// the order the run needs it: loading the plan's units, running a unit,
// packing a group table's groups when the answer stays on the card, and
// building a join's table when the build side is on the card already. A
// runner that carries the steps out itself is handed what is listed here.
//
// RUN: %python -c "print('l_suppkey,l_quantity,l_extendedprice'); [print(('' if row % 97 == 0 else str(row % 6000)) + ',' + ('' if row % 13 == 0 else str(row % 50)) + ',' + str(row / 4)) for row in range(20000)]" > %t.csv
// RUN: meld-run %S/gpu-answer-on-device.mlir --target gpu --answer-on-device \
// RUN:   --print-device-work --table tpch.lineitem=%t.csv -o %t.groups.arrow \
// RUN:   | FileCheck %s --check-prefix=GROUPS
// RUN: meld-run %S/hash-join.mlir --target gpu --device-inputs --print-device-work \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv -o %t.join.arrow \
// RUN:   | FileCheck %s --check-prefix=JOIN

// The groups are counted a tile at a time, the counts read back and added
// up, each group given its row, and each column gathered to those rows. The
// first table is too small for the 6000 groups, so the one they land in has
// room for every one of the 20000 rows.
// GROUPS:      device work:
// GROUPS-NEXT: load units
// GROUPS:      run unit {{.*}}, 11 arguments
// GROUPS:      run meld_count_claims over 16 tiles of 4096, 3 arguments
// GROUPS-NEXT: wait
// GROUPS-NEXT: wait
// GROUPS-NEXT: run meld_place_claims over 16 tiles of 4096, 4 arguments
// GROUPS-NEXT: run meld_gather_values over 65536 rows, 5 arguments
// GROUPS-NEXT: clear 768 bytes
// GROUPS-NEXT: run meld_gather_bits over 65536 rows, 4 arguments
// GROUPS:      run meld_gather_values over 65536 rows, 5 arguments
// GROUPS:      wait
// GROUPS-NOT:  run

// A join's table is built by counting the rows of each bucket, summing the
// counts a tile at a time, placing the buckets and scattering the rows.
// JOIN:      device work:
// JOIN:      run meld_count_join_rows over 7 rows, 5 arguments
// JOIN-NEXT: run meld_sum_join_buckets over 1 tiles of 4096, 3 arguments
// JOIN-NEXT: wait
// JOIN-NEXT: wait
// JOIN-NEXT: run meld_place_join_buckets over 1 tiles of 4096, 4 arguments
// JOIN-NEXT: run meld_scatter_join_rows over 7 rows, 7 arguments
// JOIN-NEXT: wait
// JOIN:      run unit {{.*}}, 11 arguments
