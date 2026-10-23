/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Meld under Velox, as a driver adapter: each driver is looked over before
// it runs, and a partial aggregation in it, with the filters and
// projections that feed it, is handed to Meld if Meld can run it. Anything
// Meld cannot run stays as Velox built it.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

namespace facebook::presto::meld {

struct MeldConfig {
  /// Whether drivers are handed to Meld at all.
  static constexpr const char *kEnabled = "meld.enabled";
  /// The libmeld-velox to load.
  static constexpr const char *kLibraryPath = "meld.library-path";
  /// How many rows are gathered before Meld runs over them.
  static constexpr const char *kRowsPerRun = "meld.rows-per-run";
  /// How many of Meld's own threads each run is made in.
  static constexpr const char *kThreads = "meld.threads";
  /// Where Meld runs: `cpu`, `gpu` for Meld's own code on an NVIDIA GPU,
  /// or `cudf` for cuDF's kernels.
  static constexpr const char *kTarget = "meld.target";

  bool enabled{false};
  std::string libraryPath;
  int64_t rowsPerRun{1 << 20};
  uint32_t threads{1};
  /// A MeldVeloxTarget.
  uint32_t target{0};

  /// Reads the keys above out of `values`, leaving the defaults for the
  /// ones that are not there.
  static MeldConfig from(const std::unordered_map<std::string, std::string> &values);
};

/// Loads the library `config` names and registers the adapter. Throws if
/// the library cannot be loaded.
void registerMeld(const MeldConfig &config, const std::string &functionPrefix);

} // namespace facebook::presto::meld
