//===- GroupTable.cpp - Grouping a row, as the runtime does it --*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/GroupTable.h"

#include "meld/Runtime/Hash.h"

#if defined(__CUDA_ARCH__)
#include <cuda/atomic>
#endif

namespace {

/// Whether the `position`th value of a row is NULL.
MELD_RT bool nullAt(uint64_t nulls, int32_t position) { return ((nulls >> position) & 1) != 0; }

//===----------------------------------------------------------------------===//
// Taking a slot
//===----------------------------------------------------------------------===//

/// What one slot's claim word says, where the table is shared. It arrives
/// cleared, so the state a slot starts in has to be the one spelled zero.
///
/// The host never writes these — a table of its own says which slots are
/// taken with a bitmap — but it does read them, to make that bitmap of
/// what a launch left behind.
enum : MeldSlotClaim {
  slotEmpty = 0,
  /// Taken, with the keys still being written. A slot passes through this
  /// and does not stay: what it costs a lane that meets it is a wait, not
  /// an answer.
  slotFilling = 1,
  /// Taken, with the keys there to be compared against.
  slotReady = meldSlotReady,
};

#if defined(__CUDA_ARCH__)

// A lane that meets a slot another is filling in waits for it, and a wait
// is only safe where the lanes of a warp can make progress apart from each
// other. Before Volta they cannot: a warp runs in lockstep, and a lane
// spinning on a lock held by a lane of its own warp never sees it
// released. Independent thread scheduling is what makes the protocol below
// sound, so the floor is asserted rather than assumed.
static_assert(__CUDA_ARCH__ >= 700, "Meld's group table needs Volta or newer (sm_70)");

/// One slot's claim word, for the reads and writes that have to be ordered
/// against the keys beside them. Taking a slot goes through `atomicCAS`
/// instead: libcu++ has no native 16-bit compare and exchange and emulates
/// one over the 32-bit word two slots share, which is the pair of slots
/// linear probing walks between.
using ClaimRef = cuda::atomic_ref<MeldSlotClaim, cuda::thread_scope_device>;

/// Takes the slot at `slot` if nothing holds it, and answers whether this
/// lane now does.
///
/// A lane that finds a slot another took a moment ago and is still filling
/// in waits here rather than answering: there is nothing to compare
/// against yet, and no way to tell whether this is the group without
/// comparing. What it waits for is a handful of stores that cannot fail
/// partway.
MELD_RT bool takeSlot(const MeldGroupTable &table, int64_t slot) {
  MeldSlotClaim *claim = static_cast<MeldSlotClaim *>(table.claims) + slot;

  // Most rows meet a slot some group holds already, which a load tells
  // without the atomic taking a slot costs.
  if (ClaimRef{*claim}.load(cuda::memory_order_acquire) == slotReady)
    return false;

  // One indivisible step that both takes the slot and says it is taken, so
  // that two lanes cannot both believe they took it.
  if (atomicCAS(claim, slotEmpty, slotFilling) == slotEmpty)
    return true;

  // Lost it, so wait for whoever holds it to finish and acquire what they
  // published — the keys this row is about to be compared against.
  while (ClaimRef{*claim}.load(cuda::memory_order_acquire) == slotFilling)
    __nanosleep(32);
  return false;
}

/// Says the slot is readable, and not before everything written into it is
/// there to be read. The release is the point: a lane that sees the claim
/// sees the keys.
MELD_RT void publishSlot(const MeldGroupTable &table, int64_t slot) {
  // Stored rather than exchanged: this lane holds the slot, so nothing
  // else is going to write the word.
  ClaimRef{static_cast<MeldSlotClaim *>(table.claims)[slot]}.store(slotReady,
                                                                   cuda::memory_order_release);
}

#else

/// Takes the slot at `slot` if nothing holds it, and answers whether this
/// thread now does. The thread has its table to itself, so which slots
/// are taken is a plain bitmap, read and written with no atomic anywhere
/// near it: there is nobody to race with and nothing to publish to.
MELD_RT bool takeSlot(const MeldGroupTable &table, int64_t slot) {
  auto *claims = static_cast<uint8_t *>(table.claims);
  if (meldBitAt(claims, slot))
    return false;
  meldSetBitTo(claims, slot, true);
  return true;
}

/// Nothing to do: the bit set in taking the slot said all there was to
/// say, and said it to nobody.
MELD_RT void publishSlot(const MeldGroupTable &, int64_t) {}

#endif

//===----------------------------------------------------------------------===//
// Keys
//===----------------------------------------------------------------------===//

/// The words a key takes: one, or a string's pointer and length.
MELD_RT int32_t keyWordsOf(const MeldColumn &column) { return column.strings ? 2 : 1; }

/// A row's keys as a slot holds them. Beside a NULL is whatever the row
/// happened to hold, which is not the same thing beside every NULL, so the
/// words are dropped and the flag alone tells the group. A string's length
/// is joined by its hash, as in `MeldStringKey`.
MELD_RT void writeCanonicalKeys(const MeldGroupTable &table, const uint64_t *keyWords,
                                uint64_t nulls, uint64_t *keys) {
  int32_t word = 0;
  for (int32_t key = 0; key < table.keyCount; ++key) {
    const MeldColumn &column = table.columns[key];
    int32_t words = keyWordsOf(column);
    if (nullAt(nulls, key)) {
      for (int32_t at = 0; at < words; ++at)
        keys[word + at] = 0;
    } else if (column.strings) {
      auto length = static_cast<uint32_t>(keyWords[word + 1]);
      auto hash = static_cast<uint32_t>(
          meldHashBytes(reinterpret_cast<const uint8_t *>(keyWords[word]), length));
      keys[word] = keyWords[word];
      keys[word + 1] = length | uint64_t{hash} << 32;
    } else {
      keys[word] = keyWords[word];
    }
    word += words;
  }
}

/// Where in the table `keys` wants to be, before any probing. The
/// capacity is a power of two, so the slot a hash lands in is its low
/// bits and no division is needed to find it. A string is hashed by its
/// length and hash, never by where its bytes are.
MELD_RT int64_t hashSlot(const MeldGroupTable &table, const uint64_t *keys) {
  uint64_t hash = 0;
  for (int32_t key = 0; key < table.keyCount; ++key) {
    const MeldColumn &column = table.columns[key];
    if (column.strings)
      ++keys;
    hash = meldMixWord(hash ^ *keys++);
  }
  return static_cast<int64_t>(hash & static_cast<uint64_t>(table.slots - 1));
}

MELD_RT bool sameBytes(const uint8_t *left, const uint8_t *right, int32_t length) {
  for (int32_t at = 0; at < length; ++at)
    if (left[at] != right[at])
      return false;
  return true;
}

/// Whether the group in `slot` is the one `keys` names.
MELD_RT bool keysMatch(const MeldGroupTable &table, int64_t slot, const uint64_t *keys,
                       uint64_t nulls) {
  for (int32_t key = 0; key < table.keyCount; ++key, ++keys) {
    const MeldColumn &column = table.columns[key];

    // NULL is a group like any other, which is what grouping asks and not
    // what a comparison answers: two rows are in one group when both
    // their keys are NULL, whatever sits in the payload beside them, and
    // a NULL is in no group with a value.
    bool storedNull = !meldIsValid(column, slot);
    if (storedNull != nullAt(nulls, key))
      return false;
    if (column.strings) {
      ++keys;
      if (storedNull)
        continue;
      MeldStringKey stored;
      std::memcpy(&stored,
                  __builtin_assume_aligned(static_cast<const uint8_t *>(column.values) +
                                               slot * sizeof(stored),
                                           alignof(MeldStringKey)),
                  sizeof(stored));
      uint64_t lengthAndHash = static_cast<uint32_t>(stored.length) | uint64_t{stored.hash} << 32;
      if (lengthAndHash != *keys ||
          !sameBytes(stored.bytes, reinterpret_cast<const uint8_t *>(keys[-1]), stored.length))
        return false;
      continue;
    }
    if (!storedNull && meldWordAt(column, slot) != *keys)
      return false;
  }
  return true;
}

/// Fills in a slot this thread has just taken. Its keys are written once,
/// and they are what the next row of the group finds and what the scan-out
/// answers with. Its measures start at the identity of their aggregate,
/// with the validity bits the buffers arrived with, which are clear and
/// say no value has been seen yet.
///
/// All of it happens while the slot is still this thread's alone. What is
/// written here is read without any atomic at all afterwards, which is
/// only sound because it is written once and never again.
MELD_RT void fillSlot(const MeldGroupTable &table, int64_t slot, const uint64_t *keys,
                      uint64_t nulls, const uint64_t *measures) {
  for (int32_t key = 0; key < table.keyCount; ++key) {
    const MeldColumn &column = table.columns[key];
    if (column.strings)
      meldWriteWords(column, slot, keys);
    else
      meldWriteWord(column, slot, *keys);
    keys += keyWordsOf(column);
    if (column.validity != nullptr)
      meldSetBitTo(column.validity, slot, !nullAt(nulls, key));
  }
  for (int32_t column = table.keyCount; column < table.columnCount; ++column) {
    meldWriteWords(table.columns[column], slot, measures);
    measures += meldWordsOf(table.columns[column]);
  }
}

//===----------------------------------------------------------------------===//
// Reporting
//===----------------------------------------------------------------------===//

#if defined(__CUDA_ARCH__)

/// An atomic on a word the whole launch shares, affordable only because a
/// lane reaches it having already walked its whole probe limit for nothing.
/// Nothing orders against it: the host reads it once the launch is over.
MELD_RT void report(MeldStatus *status, MeldStatus code) { atomicCAS(status, meldStatusOk, code); }

/// Whether some lane has reported already. Relaxed: the status publishes
/// nothing beside it, and a lane that reads it late only probes longer.
MELD_RT bool reported(MeldStatus *status) {
  return cuda::atomic_ref<MeldStatus, cuda::thread_scope_device>{*status}.load(
             cuda::memory_order_relaxed) != meldStatusOk;
}

#else

MELD_RT void report(MeldStatus *status, MeldStatus code) {
  if (*status == meldStatusOk)
    *status = code;
}

/// Whether this thread has reported already, its table being its own.
MELD_RT bool reported(MeldStatus *status) { return *status != meldStatusOk; }

#endif

//===----------------------------------------------------------------------===//
// Finding a row's slot
//===----------------------------------------------------------------------===//

MELD_RT int64_t slotFor(const MeldGroupTable &table, MeldStatus *status, const uint64_t *keys,
                        uint64_t nulls, const uint64_t *measures) {
  // Linear probing: from where the hash lands, walk on while the slots are
  // taken by other groups.
  //
  // A walk this long is a table filling up. One another lane found full is
  // grown and the launch run again, so nothing this lane does is kept.
  constexpr int64_t longWalk = 16;

  int64_t mask = table.slots - 1;
  int64_t slot = hashSlot(table, keys);
  for (int64_t step = 0; step < table.probeLimit; ++step, slot = (slot + 1) & mask) {
    // The slot was free and is now this thread's. Nothing else can be
    // looking at its keys, because nothing else will believe there are
    // any until the slot is published.
    if (takeSlot(table, slot)) {
      fillSlot(table, slot, keys, nulls, measures);
      publishSlot(table, slot);
      return slot;
    }

    if (keysMatch(table, slot, keys, nulls))
      return slot;

    if (step >= longWalk && reported(status))
      return meldNoGroupSlot;
  }

  report(status, meldStatusGroupTableFull);
  return meldNoGroupSlot;
}

} // namespace

namespace mlir::meld {

int64_t compactGroupTable(const MeldGroupTable &table) {
  const auto *claims = static_cast<const uint8_t *>(table.claims);

  // The slots holding a group are scattered over the table, and the rows a
  // unit answers with start at the front of the buffers and touch. So each
  // group is moved down over the free slots ahead of it, which is safe
  // because a group only ever moves to a slot the scan has already been
  // past: nothing is written over before it has been read.
  int64_t written = 0;
  for (int64_t slot = 0; slot < table.slots; ++slot) {
    if (!meldBitAt(claims, slot))
      continue;

    if (slot != written)
      for (int32_t index = 0; index < table.columnCount; ++index) {
        const MeldColumn &column = table.columns[index];
        meldCopyValue(column, written, slot);
        if (column.validity != nullptr)
          meldSetBitTo(column.validity, written, meldBitAt(column.validity, slot));
      }
    ++written;
  }
  return written;
}

void setGroupClaimsAfterLaunch(uint8_t *bits, const MeldSlotClaim *claims, int64_t slots) {
  // A launch leaves a slot at `slotReady` or leaves it alone. Anything
  // other than empty is a group: a slot still being filled in would mean
  // a lane that never finished, and a launch that did not finish answers
  // with nothing at all.
  for (int64_t slot = 0; slot < slots; ++slot)
    meldSetBitTo(bits, slot, claims[slot] != slotEmpty);
}

} // namespace mlir::meld

//===----------------------------------------------------------------------===//
// The entry points
//
// `meld_group_slot` is what a unit calls, and the one name here that has to
// survive compiling: the JIT resolves it by the string `RuntimeSymbols.cpp`
// registers it under. `setGroupClaimsAfterLaunch` is the host's own,
// called once a launch is back.
//===----------------------------------------------------------------------===//

MELD_RT int64_t meld_group_slot(const MeldGroupTable *table, MeldStatus *status,
                                const uint64_t *keyWords, uint64_t keyNulls,
                                const uint64_t *measureWords) {
  uint64_t keys[meldMaxGroupKeyWords];
  writeCanonicalKeys(*table, keyWords, keyNulls, keys);
  return slotFor(*table, status, keys, keyNulls, measureWords);
}

MELD_RT int64_t meld_group_claim(const MeldGroupTable *table, MeldStatus *status, int64_t slot,
                                 const uint64_t *keyWords, uint64_t keyNulls,
                                 const uint64_t *measureWords) {
  if (static_cast<uint64_t>(slot) >= static_cast<uint64_t>(table->slots)) {
    report(status, meldStatusGroupTableFull);
    return meldNoGroupSlot;
  }

  // Lost it means somebody else filled it in, which `takeSlot` waited for:
  // there is nothing to compare against here the way there is under a
  // hash, because a slot a key was counted into is that key's and no
  // other's.
  if (takeSlot(*table, slot)) {
    uint64_t keys[meldMaxGroupKeyWords];
    writeCanonicalKeys(*table, keyWords, keyNulls, keys);
    fillSlot(*table, slot, keys, keyNulls, measureWords);
    publishSlot(*table, slot);
  }
  return slot;
}
