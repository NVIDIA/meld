//===- MeldDialect.td - The meld dialect -------------------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDDIALECT_TD
#define MELD_DIALECT_MELD_IR_MELDDIALECT_TD

include "mlir/IR/DialectBase.td"

def Meld_Dialect : Dialect {
  let name = "meld";
  let cppNamespace = "::mlir::meld";

  let summary = "Relational plans, as Meld accepts them from Substrait";

  let description = [{
    The `meld` dialect models the subset of Substrait that Meld accepts, in
    Meld's own namespace. Plans in it export back to Substrait protobuf.

    Three properties shape the dialect, and are not negotiable in it:

    * **Function identity stays whole.** A call names a function declaration
      whose URN names its namespace, and keeps the name, signature and option
      preferences. The dialect never resolves a call; each backend resolves
      functions in its own lowering.

    * **Scans are logical.** A scan holds a table reference, a projection and
      pushed-down filters. Connector handles, file splits and device buffers
      are attached by a backend's lowering, never written into the dialect.

    * **Placement is an op.** A fragment groups the relations one backend
      executes, so that the partition is visible, serializable, and can be
      pinned by hand.
  }];

  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;

  let extraClassDeclaration = [{
    void registerAttributes();
    void registerOps();
    void registerTypes();
  }];
}

#endif // MELD_DIALECT_MELD_IR_MELDDIALECT_TD
