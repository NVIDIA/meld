//===- EmitSite.h - What a unit lends the code written into it --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The vocabulary a piece of a unit written outside the core is given: a
// value as the generated code carries one, and where code is being
// written.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_EMITSITE_H
#define MELD_CONVERSION_EMITSITE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"

namespace mlir::meld {

/// One field of the row being computed. A type that admits NULL is two
/// registers, the payload and the flag saying the payload means nothing; a
/// type that does not is the payload alone. A NULL's payload is zero, so
/// that code reading it without consulting the flag still reads something
/// defined.
struct FieldValue {
  Value payload;
  Value isNull;

  bool nullable() const { return static_cast<bool>(isNull); }
};

/// Where code is written, and the constants it stands on. The whole of
/// what the unit being built lends a piece of itself it did not write.
class EmitSite {
public:
  virtual ~EmitSite() = default;

  virtual OpBuilder &builder() = 0;

  /// The location code is being written under. Mutable because it moves:
  /// a helper shared by every row is built under its own.
  virtual Location &loc() = 0;

  /// A constant standing for `value`, made once per function and cached.
  virtual Value constantOf(TypedAttr value) = 0;

  virtual Value zeroOf(Type type) = 0;

  /// The value one of an integer `type`: the row a count adds.
  virtual Value oneOf(Type type) = 0;

  /// Names the code being emitted, so that what comes out says what put it
  /// there. The name becomes the prefix of the values defined under it,
  /// which `--mlir-use-nameloc-as-prefix` prints, and the chain beneath it
  /// leads back to the operation in the plan that asked for the code.
  class Scope {
  public:
    /// A scope within the one in force, named after it, so that the parts
    /// of folding a measure come out `sum.counts` and `sum.candidate`.
    Scope(EmitSite &site, const Twine &name) : Scope(site) {
      SmallString<64> qualified;
      if (auto enclosing = dyn_cast<NameLoc>(savedLoc_))
        qualified.append({enclosing.getName().strref(), "."});
      name.toVector(qualified);
      site_.loc() = NameLoc::get(site_.builder().getStringAttr(qualified), savedLoc_);
    }

    /// A scope for what `source` asked for, which starts a chain there
    /// rather than continuing the one around it.
    Scope(EmitSite &site, const Twine &name, Location source) : Scope(site) {
      site_.loc() = NameLoc::get(site_.builder().getStringAttr(name), source);
    }

    /// Code belonging to `source` and to no measure or column in
    /// particular, which is every function the units share: one is emitted
    /// the first time something happens to need it, and is no more that
    /// thing's than anything else's.
    Scope(EmitSite &site, Location source) : Scope(site) { site_.loc() = source; }

    ~Scope() { site_.loc() = savedLoc_; }

    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

  private:
    explicit Scope(EmitSite &site) : site_(site), savedLoc_(site.loc()) {}

    EmitSite &site_;
    Location savedLoc_;
  };
};

} // namespace mlir::meld

#endif // MELD_CONVERSION_EMITSITE_H
