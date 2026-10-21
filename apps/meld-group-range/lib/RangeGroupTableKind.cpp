//===- RangeGroupTableKind.cpp - The code a row finds its slot with *- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "RangeTable.h"

#include "meldgrouprange/RangeGroupTable.h"

#include "meld/Conversion/GroupTableKind.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Runtime/RuntimeSymbols.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Where this table's description sits among the pointers that follow the
/// unit's output columns. There is only one of them, and what is in it is
/// this application's own business.
constexpr int64_t descriptorPointerOffset = 0;

class RangeSlots : public GroupTableSlots {
public:
  explicit RangeSlots(GroupTableSite &site) : site_(site) {
    OpBuilder &builder = site_.builder();

    table_ = site_.bufferPointerAt(site_.fieldTypes().size() * ExecutionUnitABI::pointersPerColumn +
                                   descriptorPointerOffset);

    // Where every measure of a new group starts, written once above the
    // loops and read at every claim.
    ArrayRef<Value> identities = site_.measureIdentities();
    identities_ = site_.wordBuffer(identities.size());
    site_.packWords(identities_, llvm::map_to_vector(identities, [](Value identity) {
                      return FieldValue{identity, Value()};
                    }));

    Type i64 = builder.getI64Type();
    Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
    find_ = site_.runtimeFunction("meld_range_group_slot", i64,
                                  {pointer, pointer, i64, builder.getI1Type(), pointer});
  }

  GroupSlot emitSlotOf(ArrayRef<FieldValue> keys) override {
    OpBuilder &builder = site_.builder();
    Location loc = site_.loc();
    Type i64 = builder.getI64Type();

    // One key, and a number, so it goes over as itself rather than packed
    // into a buffer the way a table taking any number of them needs.
    FieldValue key = keys.front();
    Value word = key.payload.getType() == i64
                     ? key.payload
                     : builder.create<arith::ExtUIOp>(loc, i64, key.payload).getResult();
    Value isNull = key.isNull ? key.isNull : site_.constantOf(builder.getBoolAttr(false));

    auto callOp = builder.create<LLVM::CallOp>(
        loc, find_, ValueRange{table_, site_.status(), word, isNull, identities_});

    // A slot, or a negative number where the key was outside the range.
    Value found = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, callOp.getResult(),
                                                site_.zeroOf(i64));
    Value index =
        builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), callOp.getResult());
    return {index, found};
  }

private:
  GroupTableSite &site_;

  Value table_;
  Value identities_;
  LLVM::LLVMFuncOp find_;
};

class RangeGroupTableKind : public GroupTableKind {
public:
  StringRef name() const override { return rangeGroupTableKind; }

  std::unique_ptr<GroupTableSlots> open(GroupTableSite &site) const override {
    // A slot is an offset into a dense key range, so there is one key and
    // it is a number. Refused here rather than answered wrongly, which is
    // what a kind answering with nothing is for.
    if (site.keyColumns() != 1)
      return refuse(site, "groups by " + Twine(site.keyColumns()) + " keys");

    Type key = site.fieldTypes().front();
    if (!isa<IntegerType>(key)) {
      std::string what;
      llvm::raw_string_ostream(what) << "groups by a key of type " << key;
      return refuse(site, what);
    }

    return std::make_unique<RangeSlots>(site);
  }

private:
  std::unique_ptr<GroupTableSlots> refuse(GroupTableSite &site, const Twine &what) const {
    emitError(site.loc()) << "a group table of kind '" << name()
                          << "' addresses a single integer key directly, and this unit " << what;
    return nullptr;
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void mlir::meld::registerRangeGroupTable(int64_t low, int64_t slots) {
  static const RangeGroupTableKind kind;
  registerGroupTableKind(&kind);

  // The code above emits a call to this by name, and the JIT is told where
  // every name it may call is rather than looking any of them up, so a
  // function of an application's own has to be handed over the same way
  // Meld hands over its runtime's.
  registerRuntimeSymbol(
      {"meld_range_group_slot", reinterpret_cast<void *>(&meld_range_group_slot)});

  registerRangeGroupTableStorage(low, slots);
}
