/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "MeldLibrary.h"

#include "velox/common/base/Exceptions.h"

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <string_view>
#include <vector>

namespace facebook::presto::meld {

namespace {

// Arrow C++ does not version its symbols, so two of them in one process
// are told apart by nothing but where they are looked up. A process that
// exports any of its own Arrow's would have a shared Arrow the library
// needs bind to it. One symbol stands for all of them: every Arrow C++
// defines it.
constexpr const char *kArrowSentinel = "_ZNK5arrow6Status8ToStringB5cxx11Ev";

// The shared libraries a library names, read from the file rather than by
// loading it: loading it runs the constructors of what it needs, and that
// is too late to find out they bound to the wrong Arrow.
std::vector<std::string> neededLibraries(const std::string &path) {
  auto fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  VELOX_CHECK_GE(fd, 0, "Cannot open {}: {}", path, std::strerror(errno));
  struct stat status;
  VELOX_CHECK_EQ(fstat(fd, &status), 0, "Cannot stat {}", path);
  auto size = static_cast<size_t>(status.st_size);
  auto *mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  VELOX_CHECK(mapped != MAP_FAILED, "Cannot map {}", path);
  auto *bytes = static_cast<const char *>(mapped);

  std::vector<std::string> needed;
  auto within = [&](size_t offset, size_t length) {
    return offset <= size && length <= size - offset;
  };
  const auto *header = reinterpret_cast<const Elf64_Ehdr *>(bytes);
  bool elf64 = within(0, sizeof(Elf64_Ehdr)) &&
               std::memcmp(header->e_ident, ELFMAG, SELFMAG) == 0 &&
               header->e_ident[EI_CLASS] == ELFCLASS64 &&
               within(header->e_shoff, size_t{header->e_shnum} * sizeof(Elf64_Shdr));
  if (elf64) {
    const auto *sections = reinterpret_cast<const Elf64_Shdr *>(bytes + header->e_shoff);
    for (size_t i = 0; i < header->e_shnum; ++i) {
      const auto &dynamic = sections[i];
      if (dynamic.sh_type != SHT_DYNAMIC || dynamic.sh_link >= header->e_shnum) {
        continue;
      }
      const auto &strings = sections[dynamic.sh_link];
      if (!within(dynamic.sh_offset, dynamic.sh_size) ||
          !within(strings.sh_offset, strings.sh_size)) {
        continue;
      }
      const auto *entries = reinterpret_cast<const Elf64_Dyn *>(bytes + dynamic.sh_offset);
      for (size_t j = 0; j < dynamic.sh_size / sizeof(Elf64_Dyn); ++j) {
        if (entries[j].d_tag == DT_NULL) {
          break;
        }
        if (entries[j].d_tag == DT_NEEDED && entries[j].d_un.d_val < strings.sh_size) {
          const char *name = bytes + strings.sh_offset + entries[j].d_un.d_val;
          needed.emplace_back(name, strnlen(name, strings.sh_size - entries[j].d_un.d_val));
        }
      }
    }
  }
  munmap(mapped, size);
  VELOX_CHECK(elf64, "{} is not a 64-bit ELF shared library", path);
  return needed;
}

template <typename Fn> Fn resolve(void *handle, const char *name, const std::string &path) {
  auto *symbol = dlsym(handle, name);
  VELOX_CHECK_NOT_NULL(symbol, "{} does not export {}", path, name);
  return reinterpret_cast<Fn>(symbol);
}

} // namespace

std::shared_ptr<const MeldLibrary> MeldLibrary::load(const std::string &path) {
  if (dlsym(RTLD_DEFAULT, kArrowSentinel)) {
    for (const auto &name : neededLibraries(path)) {
      VELOX_CHECK(!std::string_view(name).starts_with("libarrow"),
                  "Not loading {}: it needs {}, and this process already exports "
                  "Arrow C++ symbols, which that Arrow would bind to. Build Meld "
                  "with -DMELD_ARROW_STATIC=ON for a library with its Arrow inside it",
                  path, name);
    }
  }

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
