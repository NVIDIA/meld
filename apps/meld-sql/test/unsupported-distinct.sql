-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A distinct aggregate is a plan Meld accepts and does not yet lower, so
-- this one gets past the importer and is refused further down. The error is
-- Meld's, reported where the query ran rather than translated, which is
-- what tells a reader that the importer had nothing to say about it.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s --table returns=%inputs/lineitem-returns.csv 2>&1 \
-- RUN:   | FileCheck %s

-- CHECK: no lowering for a distinct aggregate

SELECT count(DISTINCT l_quantity) AS kinds
FROM returns
