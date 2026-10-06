//===- LruCache.h - What a residency keeps and what it drops ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Meld copies a fragment's columns into two memories: this machine's, for
// a fragment cut out of the middle of a chunk, which a unit may only read
// laid out afresh, and a card's, for every column a kernel reads. Both
// copies are worth keeping for the next query and neither may grow without
// bound. The policy is written here once — hold what was asked for most
// recently, within the bytes allowed — and the two residencies say only
// what they hold.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_LRUCACHE_H
#define MELD_EXECUTION_LRUCACHE_H

#include <arrow/result.h>

#include <cstdint>
#include <functional>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace mlir::meld {

/// What a cache has been asked for and what it is holding. Counted from
/// the first time anything asked, so these are a process's figures rather
/// than a query's.
struct CacheStatistics {
  /// Lookups that found what they asked for, and lookups that had to make
  /// it. A miss is a copy — of a fragment column into host memory, or of
  /// a column onto a card — and a hit is that copy not made again.
  int64_t hits = 0;
  int64_t misses = 0;

  /// Entries let go of, to stay within the budget or to give an
  /// allocation that found no room what it was holding. A query that
  /// asked for one before it went still has it.
  int64_t evictions = 0;

  /// The bytes the entries held come to, and the most they are allowed
  /// to.
  int64_t bytes = 0;
  int64_t budget = 0;
};

/// What a cache holds under one key: the thing itself, and how many bytes
/// of the budget holding it takes.
template <typename Value> struct CacheEntry {
  std::shared_ptr<Value> value;
  int64_t bytes = 0;
};

/// A store of at most `budget` bytes which, when it has to make room,
/// drops the entry it has gone longest without being asked for.
///
/// Entries are handed out as shared pointers and dropped rather than
/// freed, so one evicted while a query is reading it lives until that
/// query is done with it. Eviction is therefore safe at any moment, and
/// the bytes counted are the bytes the cache holds rather than the bytes
/// resident.
template <typename Key, typename Value, typename Hash = std::hash<Key>> class LruCache {
public:
  explicit LruCache(int64_t budget) : allowed(budget) {}

  /// The entry under `key`, which `make` is asked for if the cache has
  /// not got it. It answers with the entry and the bytes holding it
  /// takes.
  ///
  /// `make` runs without the cache's lock, because making an entry is a
  /// reservation and a reservation that finds no room asks this very
  /// cache to give some back. The cost is a race: two queries may miss on
  /// the same key at once and both make it, and the second to arrive
  /// drops what it made and takes what it found.
  template <typename Make>
  arrow::Result<std::shared_ptr<Value>> lookupOrMake(const Key &key, Make &&make) {
    if (std::shared_ptr<Value> found = lookup(key))
      return found;

    ARROW_ASSIGN_OR_RAISE(CacheEntry<Value> made, make());

    std::lock_guard<std::mutex> held(mutex);
    auto found = index.find(key);
    if (found != index.end()) {
      byUse.splice(byUse.begin(), byUse, found->second);
      return found->second->entry.value;
    }

    std::shared_ptr<Value> value = made.value;
    byUse.push_front(Node{key, std::move(made)});
    index.emplace(key, byUse.begin());
    counted.bytes += byUse.front().entry.bytes;

    // What was just made may be what goes, because a budget smaller than
    // one entry is a request to keep nothing at all. The caller still has
    // what it asked for; nothing else will find it.
    makeRoom();
    return value;
  }

  /// Lets go of the entry gone longest without being asked for that
  /// nothing else is still holding, and says whether there was one.
  ///
  /// For a reservation that has found no room. A budget settled before a
  /// query cannot know what that query will need, so whatever is trying
  /// to allocate comes first: the copy this drops can be made again.
  ///
  /// Only what nothing else holds, because only that is memory. Dropping
  /// an entry a query is reading frees nothing, so a reservation that
  /// kept dropping until it had room would empty the cache of everything
  /// in use and still fail. An entry still being read is passed over, and
  /// nothing left to take is the answer.
  ///
  /// The count races harmlessly: an entry taken a moment ago may look
  /// idle, and dropping it then costs one wasted retry; an entry just let
  /// go of may look busy, and is passed over until next time.
  bool dropOldest() {
    std::lock_guard<std::mutex> held(mutex);
    for (auto node = byUse.end(); node != byUse.begin();) {
      --node;
      if (node->entry.value.use_count() > 1)
        continue;
      drop(node);
      return true;
    }
    return false;
  }

  /// Holds at most `bytes` from here on, dropping what does not fit.
  void setBudget(int64_t bytes) {
    std::lock_guard<std::mutex> held(mutex);
    allowed = bytes;
    makeRoom();
  }

  CacheStatistics statistics() const {
    std::lock_guard<std::mutex> held(mutex);
    CacheStatistics reported = counted;
    reported.budget = allowed;
    return reported;
  }

  /// Lets go of everything held, leaving the hit and miss counts alone.
  void clear() {
    std::lock_guard<std::mutex> held(mutex);
    index.clear();
    byUse.clear();
    counted.bytes = 0;
  }

private:
  /// One entry and the key it is found by. The key is here as well as in
  /// the index because dropping starts from the end of the use order,
  /// where the key would not otherwise be known.
  struct Node {
    Key key;
    CacheEntry<Value> entry;
  };

  using Order = std::list<Node>;

  /// What the cache has under `key`, counted as a hit or a miss either
  /// way, and nothing when it has not got it.
  std::shared_ptr<Value> lookup(const Key &key) {
    std::lock_guard<std::mutex> held(mutex);
    auto found = index.find(key);
    if (found == index.end()) {
      ++counted.misses;
      return nullptr;
    }
    ++counted.hits;
    byUse.splice(byUse.begin(), byUse, found->second);
    return found->second->entry.value;
  }

  /// Drops entries, least recently asked for first, until what is held
  /// fits the budget. Called with the lock held.
  void makeRoom() {
    while (counted.bytes > allowed && dropLeastRecentlyUsed())
      ;
  }

  /// Drops the one entry at the end of the use order, whether or not
  /// anything is still reading it, and says whether there was one.
  ///
  /// Being read is no reason to keep an entry here: a budget is a ceiling
  /// on what the cache holds rather than on what is resident, and what is
  /// being read lives as long as it is read either way. Called with the
  /// lock held.
  bool dropLeastRecentlyUsed() {
    if (byUse.empty())
      return false;
    drop(std::prev(byUse.end()));
    return true;
  }

  /// Lets go of the entry at `node`, which neither the use order nor the
  /// index holds afterwards. Called with the lock held.
  void drop(typename Order::iterator node) {
    counted.bytes -= node->entry.bytes;
    index.erase(node->key);
    byUse.erase(node);
    ++counted.evictions;
  }

  mutable std::mutex mutex;

  /// Most recently asked for at the front, which is the end entries are
  /// moved to on a hit and the opposite end from where they are dropped.
  Order byUse;
  std::unordered_map<Key, typename Order::iterator, Hash> index;

  CacheStatistics counted;
  int64_t allowed = 0;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_LRUCACHE_H
