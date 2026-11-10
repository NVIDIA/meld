//===- LiteralBuffer.cpp - The values a compiled unit reads ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/LiteralBuffer.h"

#include "meld/Dialect/Meld/IR/MeldAttrs.h"
#include "meld/Support/Fatal.h"

#include "llvm/ADT/APInt.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// The bits of `value` as the buffer holds them. A date and a code are
/// already integers by the time the lowering hands them over, and a
/// floating-point value goes in as the bits it is stored as.
APInt bitsOf(TypedAttr value) {
  if (auto number = dyn_cast<IntegerAttr>(value))
    return number.getValue();
  if (auto number = dyn_cast<FloatAttr>(value))
    return number.getValue().bitcastToAPInt();
  // The lowering wrote this attribute, so anything else is a bug here
  // rather than in the plan.
  fatal("a literal of a kind no buffer holds reached the runtime");
}

} // namespace

LiteralBuffer mlir::meld::literalBufferOf(ArrayAttr literals) {
  LiteralBuffer buffer;
  auto write = [&](int64_t at, const APInt &bits, int64_t bytes) {
    for (int64_t byte = 0; byte < bytes; ++byte)
      buffer[at + byte] = static_cast<uint8_t>(bits.extractBitsAsZExtValue(8, byte * 8));
  };

  SmallVector<std::pair<LiteralSlot, StringRef>> strings;
  for (Attribute literal : literals) {
    auto value = cast<TypedAttr>(literal);
    LiteralSlot slot = literalSlotAfter(value.getType(), static_cast<int64_t>(buffer.size()));

    // Resizing clears the padding the alignment left as well as the slot
    // itself, so nothing in the buffer is ever undefined.
    buffer.resize(slot.offset + slot.bytes);
    if (auto text = dyn_cast<StringConstantAttr>(value)) {
      strings.push_back({slot, text.getValue()});
      continue;
    }
    write(slot.offset, bitsOf(value).zextOrTrunc(slot.bytes * 8), slot.bytes);
  }

  for (auto [slot, text] : strings) {
    write(slot.offset, APInt(32, buffer.size()), 4);
    write(slot.offset + 4, APInt(32, text.size()), 4);
    buffer.insert(buffer.end(), text.bytes_begin(), text.bytes_end());
  }
  return buffer;
}

std::vector<LiteralBuffer> mlir::meld::literalBuffersOf(ModuleOp module) {
  auto units = module->getAttrOfType<ArrayAttr>(unitLiteralsAttrName);
  if (!units)
    return {};

  std::vector<LiteralBuffer> buffers;
  buffers.reserve(units.size());
  for (Attribute unit : units)
    buffers.push_back(literalBufferOf(cast<ArrayAttr>(unit)));
  return buffers;
}
