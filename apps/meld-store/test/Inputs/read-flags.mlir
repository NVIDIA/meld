// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The plan `dictionary-encode.test` reads the file it wrote with: the flag
// is codes of the `returnflag` domain, and the quantity beside it is an
// ordinary column, so what comes back shows both that the codes are right
// and that the rest of the table went through untouched.

meld.plan version "0.99.0" {
  meld.root names ["flag", "quantity"] {
    %rows = meld.named_table ["t"] columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>>
    meld.yield %rows : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>>
  }
}
