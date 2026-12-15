//===- RangeGroupTableKind.cpp - The code a row finds its slot with *- C++ -*-===//
//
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
// Unless the claim has nothing to do. A slot here is its key's and no
// other's, so no lane ever compares keys, and where every measure starts
// at zero — which a card's buffers arrive cleared to — there is nothing to
// fill in before the slot is anybody else's either. Taking it is then a
// store of the key and of the claim, which every lane of the group may
// make and all make the same.
//
//===----------------------------------------------------------------------===//

#include "RangeTable.h"

#include "meldgrouprange/RangeGroupTable.h"

#include "meld/Config.h"
#include "meld/Conversion/GroupTableKind.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "meld/Runtime/GroupTable.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
using namespace mlir::meld;

namespace {

class RangeSlots : public GroupTableSlots {
public:
  explicit RangeSlots(GroupTableSite &site) : site_(site) {
    OpBuilder &builder = site_.builder();
    Type i64 = builder.getI64Type();

    int64_t pointers = site_.fieldTypes().size() * ExecutionUnitABI::pointersPerColumn;
    table_ = site_.bufferPointerAt(pointers + rangeDescriptorPointer);
    keyWords_ = site_.wordBuffer(1);

    // The bottom of the range, read once above the loops. The same unit
    // runs over any range this way, the one it is given being whatever the
    // storage put here.
    low_ = builder.create<LLVM::LoadOp>(site_.loc(), i64,
                                        site_.bufferPointerAt(pointers + rangeLowPointer));

    // Where every measure of a new group starts, written once above the
    // loops and read at every claim. A 128-bit identity goes over as two
    // words, low first.
    SmallVector<FieldValue> words;
    for (Value identity : site_.measureIdentities()) {
      auto intType = dyn_cast<IntegerType>(identity.getType());
      if (!intType || intType.getWidth() <= 64) {
        words.push_back(FieldValue{identity, Value()});
        continue;
      }
      Value high = builder.create<arith::ShRUIOp>(
          site_.loc(), identity, site_.constantOf(builder.getIntegerAttr(intType, 64)));
      words.push_back(
          FieldValue{builder.create<arith::TruncIOp>(site_.loc(), i64, identity), Value()});
      words.push_back(FieldValue{builder.create<arith::TruncIOp>(site_.loc(), i64, high), Value()});
    }
    identities_ = site_.wordBuffer(words.size());
    site_.packWords(identities_, words);

    Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
    claim_ = site_.runtimeFunction("meld_group_claim", i64,
                                   {pointer, pointer, i64, pointer, i64, pointer});

    // A table a thread has to itself is in memory nobody cleared.
    claimFree_ =
        site_.shared() && llvm::all_of(site_.measureIdentities(), [](Value identity) {
          return matchPattern(identity, m_Zero()) || matchPattern(identity, m_PosZeroFloat());
        });
    if (claimFree_) {
      // The claims and how many slots there are, out of the descriptor
      // `MeldGroupTable` is.
      auto descriptor = LLVM::LLVMStructType::getLiteral(
          builder.getContext(),
          {pointer, builder.getI32Type(), builder.getI32Type(), pointer, i64, i64});
      auto field = [&](int32_t index, Type type) {
        Value at = builder.create<LLVM::GEPOp>(site_.loc(), pointer, descriptor, table_,
                                               ArrayRef<LLVM::GEPArg>{0, index});
        return builder.create<LLVM::LoadOp>(site_.loc(), type, at).getResult();
      };
      claims_ = field(3, pointer);
      slots_ = field(4, i64);
    }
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
    // A NULL is in no range, so it is sent past the end of the table too.
    Value slot = builder.create<arith::SubIOp>(loc, word, low_);
    if (keys.front().nullable()) {
      Value pastTheEnd = builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(-1));
      slot = builder.create<arith::SelectOp>(loc, keys.front().isNull, pastTheEnd, slot);
    }

    auto claim = [&] {
      return builder
          .create<LLVM::CallOp>(
              loc, claim_,
              ValueRange{table_, site_.status(), slot, keyWords_, keyNulls, identities_})
          .getResult();
    };
    Type keyType = site_.fieldTypes().front();
    if (auto nullable = dyn_cast<NullableType>(keyType))
      keyType = nullable.getValueType();
    Value taken;
    if (claimFree_ && key.getType() == keyType) {
      // A slot outside the table stops the query the way the runtime would
      // have, but here: a call into the runtime, however rarely made, costs
      // every lane the registers the runtime takes, and the lanes the card
      // can keep resident with them.
      Value inside = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, slot, slots_);
      auto ifOp = builder.create<scf::IfOp>(loc, i64, inside, /*withElseRegion=*/true);
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(ifOp.thenBlock());
      takeWithoutClaiming(slot, key);
      builder.create<scf::YieldOp>(loc, slot);
      builder.setInsertionPointToStart(ifOp.elseBlock());
      Type statusType = builder.getIntegerType(8 * sizeof(MeldStatus));
      builder.create<LLVM::AtomicCmpXchgOp>(
          loc, site_.status(), site_.constantOf(builder.getIntegerAttr(statusType, meldStatusOk)),
          site_.constantOf(builder.getIntegerAttr(statusType, meldStatusGroupTableFull)),
          LLVM::AtomicOrdering::monotonic, LLVM::AtomicOrdering::monotonic);
      builder.create<scf::YieldOp>(
          loc, builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(meldNoGroupSlot))
                   .getResult());
      taken = ifOp.getResult(0);
    } else {
      taken = claim();
    }

    Value found =
        builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, taken, site_.zeroOf(i64));
    Value index = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), taken);
    return {index, found};
  }

private:
  /// Makes `slot`, inside the table, the group of `key`: the key written,
  /// and the claim saying the slot is taken for the scan-out to find.
  void takeWithoutClaiming(Value slot, Value key) {
    OpBuilder &builder = site_.builder();
    Location loc = site_.loc();
    Value index = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), slot);
    site_.storeField(0, index, FieldValue{key, Value()});

    Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
    Type claimType = builder.getIntegerType(8 * sizeof(MeldSlotClaim));
    Value at = builder.create<LLVM::GEPOp>(loc, pointer, claimType, claims_, ValueRange{slot});
    builder.create<LLVM::StoreOp>(
        loc, site_.constantOf(builder.getIntegerAttr(claimType, meldSlotReady)), at,
        /*alignment=*/sizeof(MeldSlotClaim), /*isVolatile=*/false, /*isNonTemporal=*/false,
        /*isInvariantGroup=*/false, LLVM::AtomicOrdering::monotonic);
  }

  GroupTableSite &site_;

  /// Whether the table is a card's and every measure starts at zero, which
  /// is what lets a slot be taken without the runtime; and then the claims
  /// and how many slots there are, read above the loops.
  bool claimFree_ = false;
  Value claims_;
  Value slots_;

  Value table_;
  Value keyWords_;
  Value identities_;
  Value low_;
  LLVM::LLVMFuncOp claim_;
};

class RangeGroupTableKind : public GroupTableKind {
public:
  StringRef name() const override { return rangeGroupTableKind; }

  std::unique_ptr<GroupTableSlots> open(GroupTableSite &site) const override {
    // A slot is an offset into a dense key range, so there is one key and
    // it is a number. One admitting NULL is taken too, a column often
    // admitting NULL that holds none, and a row whose key is NULL stops the
    // query the way a key outside the range does.
    if (site.keyColumns() != 1)
      return refuse(site, "groups by " + Twine(site.keyColumns()) + " keys");

    Type key = site.fieldTypes().front();
    if (auto nullable = dyn_cast<NullableType>(key))
      key = nullable.getValueType();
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

void mlir::meld::registerRangeGroupTable() {
  // Never torn down, Meld holding the pointer for as long as the process
  // runs. Nothing of the range is in here: it reaches the code this writes
  // through the table the storage hands over.
  static RangeGroupTableKind kind;
  registerGroupTableKind(&kind);

  registerRangeGroupTableStorage();
#if MELD_ENABLE_CUDA
  registerRangeGroupTableOnDevice();
#endif
}
