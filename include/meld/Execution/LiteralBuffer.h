//===- LiteralBuffer.h - The values a compiled unit reads -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where a plan's literals go. A unit does not carry the values the query
// was written with: it is handed a buffer of them and loads each one once,
// above the loops. Every literal takes this road, wherever it stands in the
// plan, and a dictionary-encoded string is one too — the code it stands for
// is worked out while the plan is lowered and written into the buffer.
//
// The point is the cache: two queries alike but for their values lower to
// the same unit, so the second of them finds its code already compiled.
//
// The lowering and the runtime both include this, because they have to
// agree on where in the buffer each value sits.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_LITERALBUFFER_H
#define MELD_EXECUTION_LITERALBUFFER_H

#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace mlir::meld {

/// The attribute a lowered module carries its units' literals under: one
/// array per unit, in the order the units are numbered, each in slot
/// order. On the module and not on the units, since the cache is keyed on
/// their text and the values are what must stay out of it.
inline constexpr StringRef unitLiteralsAttrName = "meld.literals";

/// Where one literal sits in a unit's buffer.
struct LiteralSlot {
  int64_t offset = 0;
  int64_t bytes = 0;
};

/// The slot a value of `payloadType` takes in a buffer `filled` bytes
/// long. A value is as wide as it is and sits at a multiple of its own
/// width, so that a load of it is aligned; the gap that leaves is padding
/// nothing reads. A boolean takes a byte, there being no narrower load.
///
/// A string takes eight: the 32-bit offset of its bytes from the start of
/// the buffer and their 32-bit count. The bytes follow every slot, so that
/// where a slot sits does not depend on how long any string is.
inline LiteralSlot literalSlotAfter(Type payloadType, int64_t filled) {
  int64_t bytes = isa<StringType>(payloadType)
                      ? 8
                      : std::max<int64_t>(payloadType.getIntOrFloatBitWidth() / 8, 1);
  return {(filled + bytes - 1) / bytes * bytes, bytes};
}

/// The values of one unit. Bytes rather than anything typed, the slots
/// being of mixed widths and reached by the offset they were compiled
/// with.
using LiteralBuffer = std::vector<uint8_t>;

/// The buffer `literals` comes to: each value at the slot
/// `literalSlotAfter` gives it, least significant byte first, with the
/// padding between them zeroed. Little-endian because every machine Meld
/// targets is, the same assumption a bitmap is read under.
LiteralBuffer literalBufferOf(ArrayAttr literals);

/// One buffer per unit of a lowered `module`, read off
/// `unitLiteralsAttrName`. Empty where no unit of it reads a literal.
std::vector<LiteralBuffer> literalBuffersOf(ModuleOp module);

} // namespace mlir::meld

#endif // MELD_EXECUTION_LITERALBUFFER_H
