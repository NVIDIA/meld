/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// libmeld-velox, loaded at run time. Velox and Meld are each linked against
// an Arrow C++ of their own, at versions that do not agree, so Meld is never
// linked into the process: it is loaded beside it, with its symbols kept out
// of the scope Velox's are looked up in, and spoken to through the Arrow C
// data interface alone.

#pragma once

#include "velox/vector/arrow/Abi.h"

#include "meldvelox/MeldVelox.h"

#include <memory>
#include <string>

namespace facebook::presto::meld {

class MeldLibrary {
public:
  /// Loads the library at `path`. Throws if it cannot be loaded, if it
  /// speaks another version of the interface, or if loading it would put a
  /// second Arrow C++ where the process's own could reach it.
  static std::shared_ptr<const MeldLibrary> load(const std::string &path);

  /// The columns `plan` reads, as Meld reads them.
  /// Throws with Meld's reason if the plan is not one it can read.
  void inputSchema(const std::string &plan, ArrowSchema &schema) const;

  /// Whether Meld can run `plan`; if so, fills `answerSchema` with what it
  /// answers, and if not, fills `reason` with why not.
  bool check(const std::string &plan, const MeldVeloxOptions &options, ArrowSchema &answerSchema,
             std::string &reason) const;

  /// Runs `plan` over `count` batches, releasing them and `schema`. Throws
  /// with Meld's reason if the run fails.
  void run(const std::string &plan, const MeldVeloxOptions &options, ArrowSchema &schema,
           ArrowArray *batches, size_t count, ArrowSchema &answerSchema, ArrowArray &answer) const;

  const std::string &path() const { return path_; }

private:
  MeldLibrary() = default;

  std::string takeError(char *error) const;

  std::string path_;
  void *handle_{nullptr};
  decltype(&meld_velox_input_schema) inputSchema_{nullptr};
  decltype(&meld_velox_check) check_{nullptr};
  decltype(&meld_velox_run) run_{nullptr};
  decltype(&meld_velox_free) free_{nullptr};
};

} // namespace facebook::presto::meld
