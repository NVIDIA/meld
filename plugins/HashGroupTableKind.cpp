//===- HashGroupTableKind.cpp - Finding a group's slot by hash --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The code a unit finds a row's slot with. Where that slot's memory comes
// from is the other half of this kind, in `lib/Execution`, and the two
// agree on only what is below: which of the pointers after a unit's output
// columns is the table's, and what the runtime is handed.
//
//===----------------------------------------------------------------------===//

#include "Builtins.h"

#include "meld/Conversion/GroupTableKind.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Where this table's description sits among the pointers that follow a
/// unit's output columns: a `MeldGroupTable`, which says what the runtime
/// needs to find a group in those buffers — where each column is and how
/// wide its values are, which slots are taken and how many there are.
/// The unit passes it back unread, because everything done with it is
/// done in the runtime.
///
/// Which pointer is which is between a kind and its own storage, which is
/// why it is here and not in the ABI: that only says there are some.
constexpr int64_t descriptorPointerOffset = 0;

/// Meld's own table. Which slot a row's keys belong in is a question
/// about memory — probing, and claiming a slot if this is the group's
/// first row — and nothing in it depends on the plan, so the runtime
/// answers it and all the unit says is what the keys came to: a word
/// each, and which of them are NULL.
class HashSlots : public GroupTableSlots {
public:
  explicit HashSlots(GroupTableSite &site) : site_(site) {
    OpBuilder &builder = site_.builder();

    // What it takes to read the output buffers as a hash table follows
    // the columns: one pointer, which the unit hands over unread.
    table_ = site_.bufferPointerAt(site_.fieldTypes().size() * ExecutionUnitABI::pointersPerColumn +
                                   descriptorPointerOffset);
    keyWords_ = site_.wordBuffer(site_.keyColumns());

    // Where every measure of a new group starts. It is the same at every
    // row, so it is written once here and read at every claim.
    // A 128-bit identity goes over as two words, low first.
    SmallVector<FieldValue> words;
    Type i64 = builder.getI64Type();
    Location loc = site_.loc();
    for (Value identity : site_.measureIdentities()) {
      auto intType = dyn_cast<IntegerType>(identity.getType());
      if (!intType || intType.getWidth() <= 64) {
        words.push_back(FieldValue{identity, Value()});
        continue;
      }
      Value high = builder.create<arith::ShRUIOp>(
          loc, identity, site_.constantOf(builder.getIntegerAttr(intType, 64)));
      words.push_back(FieldValue{builder.create<arith::TruncIOp>(loc, i64, identity), Value()});
      words.push_back(FieldValue{builder.create<arith::TruncIOp>(loc, i64, high), Value()});
    }
    identities_ = site_.wordBuffer(words.size());
    site_.packWords(identities_, words);

    Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
    find_ = site_.runtimeFunction("meld_group_slot", builder.getI64Type(),
                                  {pointer, pointer, pointer, builder.getI64Type(), pointer});
  }

  GroupSlot emitSlotOf(ArrayRef<FieldValue> keys) override {
    OpBuilder &builder = site_.builder();
    Location loc = site_.loc();

    Value keyNulls = site_.packWords(keyWords_, keys);
    auto callOp = builder.create<LLVM::CallOp>(
        loc, find_, ValueRange{table_, site_.status(), keyWords_, keyNulls, identities_});

    // A slot, or a negative number where the table had no room.
    Value found = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, callOp.getResult(),
                                                site_.zeroOf(builder.getI64Type()));
    Value index =
        builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), callOp.getResult());
    return {index, found};
  }

private:
  GroupTableSite &site_;

  /// What the runtime is handed to find a row's slot: the table itself,
  /// the keys it is given a row at a time in, and what a measure of a
  /// group nothing has been folded into yet holds.
  Value table_;
  Value keyWords_;
  Value identities_;
  LLVM::LLVMFuncOp find_;
};

class HashGroupTable : public GroupTableKind {
public:
  StringRef name() const override { return openAddressingGroupTableKind; }

  std::unique_ptr<GroupTableSlots> open(GroupTableSite &site) const override {
    return std::make_unique<HashSlots>(site);
  }
};

} // namespace

void mlir::meld::registerBuiltinGroupTableKinds() {
  static const HashGroupTable hash;
  registerGroupTableKind(&hash);
}
