// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A version is held as the three numbers Substrait states, so an absent patch
// number is read as zero and printed back as zero rather than kept as text.

// RUN: meld-opt %s | FileCheck %s

// CHECK: meld.plan version "0.99.0"
meld.plan version "0.99" {}

// CHECK: meld.plan version "0.99.0"
meld.plan version "0.99.0" {}

// CHECK: meld.plan version "12.34.56"
meld.plan version "12.34.56" {}
