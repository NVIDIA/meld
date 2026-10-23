/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "MeldLibrary.h"

#include "velox/common/base/Exceptions.h"

#include <dlfcn.h>

namespace facebook::presto::meld {

namespace {

// Arrow C++ does not version its symbols, so two of them in one process
// are told apart by nothing but where they are looked up. A process that
// exports any of its own Arrow's would have the library's Arrow bind to it.
// One symbol stands for all of them: every Arrow C++ defines it.
constexpr const char *kArrowSentinel = "_ZNK5arrow6Status8ToStringB5cxx11Ev";

template <typename Fn> Fn resolve(void *handle, const char *name, const std::string &path) {
  auto *symbol = dlsym(handle, name);
  VELOX_CHECK_NOT_NULL(symbol, "{} does not export {}", path, name);
  return reinterpret_cast<Fn>(symbol);
}

} // namespace

std::shared_ptr<const MeldLibrary> MeldLibrary::load(const std::string &path) {
  VELOX_CHECK_NULL(dlsym(RTLD_DEFAULT, kArrowSentinel),
                   "Not loading {}: this process already exports Arrow C++ symbols, "
                   "which the library's own Arrow C++ would bind to",
                   path);

  auto *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  VELOX_CHECK_NOT_NULL(handle, "Cannot load {}: {}", path, dlerror());

  std::shared_ptr<MeldLibrary> library(new MeldLibrary());
  library->path_ = path;
  library->handle_ = handle;

  auto abiVersion =
      resolve<decltype(&meld_velox_abi_version)>(handle, "meld_velox_abi_version", path);
  VELOX_CHECK_EQ(abiVersion(), MELD_VELOX_ABI_VERSION, "{} speaks another version of the interface",
                 path);

  library->inputSchema_ =
      resolve<decltype(&meld_velox_input_schema)>(handle, "meld_velox_input_schema", path);
  library->check_ = resolve<decltype(&meld_velox_check)>(handle, "meld_velox_check", path);
  library->run_ = resolve<decltype(&meld_velox_run)>(handle, "meld_velox_run", path);
  library->free_ = resolve<decltype(&meld_velox_free)>(handle, "meld_velox_free", path);

  // The library stays loaded for as long as the process does: compiled
  // code it handed out may still be referred to, and unloading LLVM is not
  // something it is built to survive.
  return library;
}

std::string MeldLibrary::takeError(char *error) const {
  std::string message = error ? error : "Meld gave no reason";
  free_(error);
  return message;
}

void MeldLibrary::inputSchema(const std::string &plan, ArrowSchema &schema) const {
  char *error = nullptr;
  if (inputSchema_(plan.data(), plan.size(), &schema, &error)) {
    VELOX_FAIL(takeError(error));
  }
}

bool MeldLibrary::check(const std::string &plan, const MeldVeloxOptions &options,
                        ArrowSchema &answerSchema, std::string &reason) const {
  char *error = nullptr;
  if (check_(plan.data(), plan.size(), &options, &answerSchema, &error)) {
    reason = takeError(error);
    return false;
  }
  return true;
}

void MeldLibrary::run(const std::string &plan, const MeldVeloxOptions &options, ArrowSchema &schema,
                      ArrowArray *batches, size_t count, ArrowSchema &answerSchema,
                      ArrowArray &answer) const {
  char *error = nullptr;
  if (run_(plan.data(), plan.size(), &options, &schema, batches, count, &answerSchema, &answer,
           &error)) {
    VELOX_FAIL(takeError(error));
  }
}

} // namespace facebook::presto::meld
