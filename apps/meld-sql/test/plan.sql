-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- What a query turns into, so that the shape of it is a thing the tests
-- state rather than a thing only the answer implies. The table named is the
-- one bound, at the types its file holds; the filter and the projection are
-- regions over the columns read; and the literals DuckDB wrapped in a cast
-- to double arrive as plain double literals, because Meld has the type and
-- not the cast.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table tpch.lineitem=%inputs/lineitem.csv --emit-mlir \
-- RUN:   | FileCheck %s

-- CHECK: meld.plan version
-- CHECK-DAG: meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
-- CHECK-DAG: meld.extension_urn @arithmetic "extension:io.substrait:functions_arithmetic"
-- CHECK-DAG: meld.function @[[LT:[a-z_0-9]+]] in @comparison "lt:any_any"
-- CHECK-DAG: meld.function @[[MUL:[a-z_0-9]+]] in @arithmetic "multiply:fp64_fp64"

-- CHECK: meld.root names ["doubled"]
-- CHECK: meld.named_table ["tpch", "lineitem"] columns ["l_quantity"]
-- CHECK-SAME: !meld.relation<!meld.nullable<f64>>

-- CHECK: meld.filter
-- CHECK: meld.literal 2.400000e+01 : f64
-- CHECK: meld.call @[[LT]](%{{.*}}) : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
-- CHECK: meld.yield

-- CHECK: meld.project
-- CHECK: meld.literal 2.000000e+00 : f64
-- CHECK: meld.call @[[MUL]](%{{.*}}) : (!meld.nullable<f64>, f64) -> !meld.nullable<f64>
-- CHECK: meld.yield
-- CHECK-SAME: !meld.nullable<f64>

SELECT l_quantity * 2 AS doubled
FROM tpch.lineitem
WHERE l_quantity < 24
