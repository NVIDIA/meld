//===- GroupTableKind.cpp - Where a group's running totals are --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/GroupTableKind.h"

#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/GroupTable.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

//===----------------------------------------------------------------------===//
// A hash table in the output buffers
//===----------------------------------------------------------------------===//

/// Where this table's description sits among the pointers that follow a
/// unit's output columns: a `MeldGroupTable`, which says what the runtime
/// needs to find a group in those buffers — where each column is and how
/// wide its values are, which slots are taken and how many there are.
/// The unit passes it back unread, because everything done with it is
/// done in the runtime.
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
    ArrayRef<Value> identities = site_.measureIdentities();
    identities_ = site_.wordBuffer(identities.size());
    site_.packWords(identities_, llvm::map_to_vector(identities, [](Value identity) {
                      return FieldValue{identity, Value()};
                    }));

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
  StringRef name() const override { return "hash"; }

  std::unique_ptr<GroupTableSlots> open(GroupTableSite &site) const override {
    return std::make_unique<HashSlots>(site);
  }
};

//===----------------------------------------------------------------------===//
// The registry
//===----------------------------------------------------------------------===//

llvm::StringMap<const GroupTableKind *> &registry() {
  static auto *kinds = [] {
    static const HashGroupTable hash;

    auto *registered = new llvm::StringMap<const GroupTableKind *>;
    registered->insert({hash.name(), &hash});
    return registered;
  }();
  return *kinds;
}

} // namespace

void mlir::meld::registerGroupTableKind(const GroupTableKind *kind) {
  registry()[kind->name()] = kind;
}

const GroupTableKind *mlir::meld::groupTableKindFor(StringRef name) {
  return registry().lookup(name);
}
