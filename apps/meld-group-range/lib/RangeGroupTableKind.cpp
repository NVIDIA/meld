//===- RangeGroupTableKind.cpp - The code a row finds its slot with *- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Finding the slot is a subtraction, which is the whole point of this
// table. What happens to the slot afterwards is `meld_group_claim`, which
// is Meld's and is the same whatever chose the slot — so there is no code
// here that a card could not run, and the device half of this table is
// only a question of where the memory comes from.
//
//===----------------------------------------------------------------------===//

#include "RangeTable.h"

#include "meldgrouprange/RangeGroupTable.h"

#include "meld/Config.h"
#include "meld/Conversion/GroupTableKind.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::meld;

namespace {

class RangeSlots : public GroupTableSlots {
public:
  RangeSlots(GroupTableSite &site, int64_t low) : site_(site) {
    OpBuilder &builder = site_.builder();
    Type i64 = builder.getI64Type();

    table_ = site_.bufferPointerAt(site_.fieldTypes().size() * ExecutionUnitABI::pointersPerColumn +
                                   rangeDescriptorPointer);
    keyWords_ = site_.wordBuffer(1);
    low_ = site_.constantOf(builder.getI64IntegerAttr(low));

    // Where every measure of a new group starts, written once above the
    // loops and read at every claim.
    ArrayRef<Value> identities = site_.measureIdentities();
    identities_ = site_.wordBuffer(identities.size());
    site_.packWords(identities_, llvm::map_to_vector(identities, [](Value identity) {
                      return FieldValue{identity, Value()};
                    }));

    Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
    claim_ = site_.runtimeFunction("meld_group_claim", i64,
                                   {pointer, pointer, i64, pointer, i64, pointer});
  }

  GroupSlot emitSlotOf(ArrayRef<FieldValue> keys) override {
    OpBuilder &builder = site_.builder();
    Location loc = site_.loc();
    Type i64 = builder.getI64Type();

    // The key goes over twice: as the number the slot is counted from, and
    // as the word the claim writes into the slot it takes.
    Value keyNulls = site_.packWords(keyWords_, keys);
    Value key = keys.front().payload;
    Value word =
        key.getType() == i64 ? key : builder.create<arith::ExtUIOp>(loc, i64, key).getResult();

    // The slot is the key counted from the bottom of the range. A key below
    // it wraps to a very large number, which is outside the table the same
    // way a key above it is, and the claim rejects both with one comparison.
    Value slot = builder.create<arith::SubIOp>(loc, word, low_);

    auto callOp = builder.create<LLVM::CallOp>(
        loc, claim_, ValueRange{table_, site_.status(), slot, keyWords_, keyNulls, identities_});

    Value found = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, callOp.getResult(),
                                                site_.zeroOf(i64));
    Value index =
        builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), callOp.getResult());
    return {index, found};
  }

private:
  GroupTableSite &site_;

  Value table_;
  Value keyWords_;
  Value identities_;
  Value low_;
  LLVM::LLVMFuncOp claim_;
};

class RangeGroupTableKind : public GroupTableKind {
public:
  explicit RangeGroupTableKind(int64_t low) : low_(low) {}

  StringRef name() const override { return rangeGroupTableKind; }

  std::unique_ptr<GroupTableSlots> open(GroupTableSite &site) const override {
    // A slot is an offset into a dense key range, so there is one key and
    // it is a number. A key admitting NULL is a type of its own and so is
    // turned down here too, which is as it should be: a NULL is not a
    // number and is in no range of them.
    if (site.keyColumns() != 1)
      return refuse(site, "groups by " + Twine(site.keyColumns()) + " keys");

    Type key = site.fieldTypes().front();
    if (!isa<IntegerType>(key)) {
      std::string what;
      llvm::raw_string_ostream(what) << "groups by a key of type " << key;
      return refuse(site, what);
    }

    return std::make_unique<RangeSlots>(site, low_);
  }

private:
  std::unique_ptr<GroupTableSlots> refuse(GroupTableSite &site, const Twine &what) const {
    emitError(site.loc()) << "a group table of kind '" << name()
                          << "' addresses a single integer key directly, and this unit " << what;
    return nullptr;
  }

  int64_t low_;
};

} // namespace

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void mlir::meld::registerRangeGroupTable(int64_t low, int64_t slots) {
  // Never torn down, Meld holding the pointer for as long as the process
  // runs, and settable twice so that a program may change the range.
  static std::optional<RangeGroupTableKind> kind;
  kind.emplace(low);
  registerGroupTableKind(&*kind);

  registerRangeGroupTableStorage(low, slots);
#if MELD_ENABLE_CUDA
  registerRangeGroupTableOnDevice(low, slots);
#endif
}
