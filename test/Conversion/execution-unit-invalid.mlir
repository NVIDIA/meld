// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit --split-input-file --verify-diagnostics

// A function the lowering does not know is an error rather than a silently
// wrong answer.
meld.plan version "0.99.0" {
  meld.extension_urn @rounding "urn:rounding"
  meld.function @exotic in @rounding "bankers_round:fp64"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %p = meld.project %t {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for the function 'bankers_round:fp64'}}
      %rounded = meld.call @exotic(%x) : (f64) -> f64
      meld.yield %rounded : f64
    } : !meld.relation<f64>
    meld.yield %p : !meld.relation<f64>
  }
}

// -----

// The year is the only part of a date `extract` takes so far.
meld.plan version "0.99.0" {
  meld.extension_urn @datetime "urn:datetime"
  meld.function @extract in @datetime "extract:req_date"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["d"] : !meld.relation<!meld.date>
    %p = meld.project %t {
    ^bb0(%d: !meld.date):
      // expected-error @+1 {{no lowering for 'extract' of MONTH}}
      %month = meld.call @extract(MONTH, %d) : (!meld.date) -> i64
      meld.yield %month : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// -----

// The year of an infinite date is NULL, which a type admitting none cannot
// hold, whether or not the dates read are infinite.
meld.plan version "0.99.0" {
  meld.extension_urn @datetime "urn:datetime"
  meld.function @extract in @datetime "extract:req_date"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["d"] : !meld.relation<!meld.date>
    %p = meld.project %t {
    ^bb0(%d: !meld.date):
      // expected-error @+1 {{'extract' of YEAR answers NULL for an infinite date, so it answers a type admitting NULL}}
      %year = meld.call @extract(YEAR, %d) : (!meld.date) -> i64
      meld.yield %year : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// -----

// A grouped measure keeps its running total in its output column and the
// flag saying it has seen a row in that column's validity bit, so a column
// admitting no NULL has nowhere to keep the flag. Nor could it answer for
// a group whose every value was NULL, which has no total.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["key", "total"] {
    %t = meld.named_table ["t"] columns ["k", "x"] : !meld.relation<i64, f64>
    %total = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: f64):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: f64):
      // expected-error @+1 {{no lowering for a grouped 'sum' answering in a type admitting no NULL}}
      %sum = meld.measure all @sum(%x) : (f64) -> f64
      meld.yield %sum : f64
    } : !meld.relation<i64, f64>
    meld.yield %total : !meld.relation<i64, f64>
  }
}

// -----

// A group's running total is a value of the column it is kept in, and a
// boolean column is a bitmap of a bit to a row. Nothing Meld can add up
// answers in one.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["key", "any"] {
    %t = meld.named_table ["t"] columns ["k", "x"] : !meld.relation<i64, f64>
    %counted = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: f64):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: f64):
      // expected-error @+1 {{no lowering for a grouped 'count' answering in a boolean}}
      %any = meld.measure all @count(%x) : (f64) -> i1
      meld.yield %any : i1
    } : !meld.relation<i64, i1>
    meld.yield %counted : !meld.relation<i64, i1>
  }
}

// -----

// Nor is DISTINCT: telling duplicates apart needs the same.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["customers"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for a distinct aggregate yet}}
      %count = meld.measure distinct @count(%x) : (f64) -> i64
      meld.yield %count : i64
    } : !meld.relation<i64>
    meld.yield %total : !meld.relation<i64>
  }
}

// -----

// An aggregate function the lowering does not know.
meld.plan version "0.99.0" {
  meld.extension_urn @statistics "urn:statistics"
  meld.function @median in @statistics "median:fp64"

  meld.root names ["middle"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for the aggregate function 'median:fp64'}}
      %middle = meld.measure all @median(%x) : (f64) -> f64
      meld.yield %middle : f64
    } : !meld.relation<f64>
    meld.yield %total : !meld.relation<f64>
  }
}

// -----

// Only COUNT is over the rows themselves. The others are over a value, and
// there is nothing for them to accumulate without one.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      // expected-error @+1 {{'sum' has nothing to aggregate}}
      %sum = meld.measure all @sum() : () -> f64
      meld.yield %sum : f64
    } : !meld.relation<f64>
    meld.yield %total : !meld.relation<f64>
  }
}

// -----

// A projection above an aggregation may choose among its keys and
// measures, and that is all. This one computes: neither the sum nor the
// count a call left is the one the answer has, so there is nowhere in a
// unit for the division to go. It belongs to a pass over the groups,
// which the lowering does not have.
//
// The division this plan spells out is the very one an average is made
// of, and an average is lowered — see `execution-unit-average.mlir`. The
// difference is who owns it. There the division is a measure's, so the
// aggregation knows it is coming and the answer takes it; here it is an
// expression over two measures that already stand on their own, and
// recognising an arbitrary expression as an average is not something the
// lowering sets out to do. A plan that wants the average asks for the
// average.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"
  meld.function @divide in @arithmetic "divide:fp64"

  meld.root names ["mean"] {
    %t = meld.named_table ["t"] columns ["x"]
        : !meld.relation<!meld.nullable<f64>>
    %summary = meld.aggregate %t keys {
    ^bb0(%x: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%x: !meld.nullable<f64>):
      %total = meld.measure all @sum(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %rows = meld.measure all @count(%x) : (!meld.nullable<f64>) -> i64
      meld.yield %total, %rows : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.nullable<f64>, i64>

    // expected-error @+1 {{no lowering for a projection above an aggregation that computes a field}}
    %mean = meld.project %summary {
    ^bb0(%total: !meld.nullable<f64>, %rows: i64):
      %mean = meld.call @divide(%total, %rows)
          : (!meld.nullable<f64>, i64) -> !meld.nullable<f64>
      meld.yield %mean : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
    meld.yield %mean : !meld.relation<!meld.nullable<f64>>
  }
}

// -----

// An average adds its values up in a wider type than it answers in,
// because values near the top of a type add up past it long before their
// average leaves it. A date has no such wider type, and the reason is not
// that one is missing: a date is a point in time rather than a quantity,
// so there is nothing for a sum of dates to mean and no average to take.
// Substrait declares an average of each integer width and of each float
// and of nothing else.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:date"

  meld.root names ["mean"] {
    %t = meld.named_table ["t"] columns ["d"] : !meld.relation<!meld.date>
    %summary = meld.aggregate %t keys {
    ^bb0(%d: !meld.date):
      meld.yield
    } measures {
    ^bb0(%d: !meld.date):
      // expected-error @+1 {{no lowering for an average of '!meld.nullable<!meld.date>'}}
      %mean = meld.measure all @avg(%d) : (!meld.date) -> !meld.nullable<!meld.date>
      meld.yield %mean : !meld.nullable<!meld.date>
    } : !meld.relation<!meld.nullable<!meld.date>>
    meld.yield %summary : !meld.relation<!meld.nullable<!meld.date>>
  }
}

// -----

// An average of no rows is NULL, and a column admitting no NULL cannot
// say so. Every other measure can: a sum or a count of no rows answers
// with the zero it started from, and a least or a greatest of none is the
// one case those cannot answer, which is why they are refused the same
// way when they group. An average is refused whether it groups or not,
// because a quotient by a count of zero is not a number to hand back.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:fp64"

  meld.root names ["mean"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.nullable<f64>>
    %summary = meld.aggregate %t keys {
    ^bb0(%x: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%x: !meld.nullable<f64>):
      // expected-error @+1 {{no lowering for an average answering in a type admitting no NULL}}
      %mean = meld.measure all @avg(%x) : (!meld.nullable<f64>) -> f64
      meld.yield %mean : f64
    } : !meld.relation<f64>
    meld.yield %summary : !meld.relation<f64>
  }
}

// -----

// A boolean is the one integer with no average, for the same reason: it
// is a truth rather than a quantity, and nothing Meld can add up answers
// in one.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:bool"

  meld.root names ["mean"] {
    %t = meld.named_table ["t"] columns ["b"] : !meld.relation<i1>
    %summary = meld.aggregate %t keys {
    ^bb0(%b: i1):
      meld.yield
    } measures {
    ^bb0(%b: i1):
      // expected-error @+1 {{no lowering for an average of '!meld.nullable<i1>'}}
      %mean = meld.measure all @avg(%b) : (i1) -> !meld.nullable<i1>
      meld.yield %mean : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>>
    meld.yield %summary : !meld.relation<!meld.nullable<i1>>
  }
}

// -----

// A code is not a quantity and not a place in any order: it says which
// string a row holds, and a dictionary numbers a string when it first
// arrives. So the greatest code of a group is the string stored latest out
// of the ones the group holds, which is the greatest of nothing anyone
// asked for. Counting rows is the one fold that does not read the codes as
// numbers.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @max in @arithmetic "max:i32"

  meld.root names ["last"] {
    %t = meld.named_table ["t"] columns ["country"]
        : !meld.relation<!meld.dict_string<"country">>
    %summary = meld.aggregate %t keys {
    ^bb0(%country: !meld.dict_string<"country">):
      meld.yield
    } measures {
    ^bb0(%country: !meld.dict_string<"country">):
      // expected-error @+1 {{'max' over '!meld.dict_string<"country">' not supported yet}}
      %last = meld.measure all @max(%country)
          : (!meld.dict_string<"country">) -> !meld.nullable<!meld.dict_string<"country">>
      meld.yield %last : !meld.nullable<!meld.dict_string<"country">>
    } : !meld.relation<!meld.nullable<!meld.dict_string<"country">>>
    meld.yield %summary : !meld.relation<!meld.nullable<!meld.dict_string<"country">>>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["country"] {
    %t = meld.named_table ["t"] columns ["a"] : !meld.relation<!meld.dict_string<"country">>
    %kept = meld.filter %t {
    ^bb0(%a: !meld.dict_string<"country">):
      // expected-error @+1 {{no dictionary bound to domain 'country'}}
      %algeria = meld.literal #meld.string<"ALGERIA">
      %keep = meld.call @eq(%a, %algeria)
          : (!meld.dict_string<"country">, !meld.string) -> i1
      meld.yield %keep : i1
    }
    meld.yield %kept : !meld.relation<!meld.dict_string<"country">>
  }
}

// -----

// What a string is a string of comes from the column it is compared
// against, so one compared against an integer is of nothing.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
    %kept = meld.filter %t {
    ^bb0(%a: i32):
      // expected-error @+1 {{a string compared against nothing stored as codes, so it is of no domain}}
      %algeria = meld.literal #meld.string<"ALGERIA">
      %keep = meld.call @eq(%a, %algeria) : (i32, !meld.string) -> i1
      meld.yield %keep : i1
    }
    meld.yield %kept : !meld.relation<i32>
  }
}

// -----

// Codes run in the order the strings were first stored, so the lesser
// code is not the lesser string.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @lt in @arithmetic "lt:i32_i32"

  meld.root names ["country"] {
    %t = meld.named_table ["t"] columns ["a", "b"]
        : !meld.relation<!meld.dict_string<"country">, !meld.dict_string<"country">>
    %kept = meld.filter %t {
    ^bb0(%a: !meld.dict_string<"country">, %b: !meld.dict_string<"country">):
      // expected-error @+1 {{no lowering for 'lt' over dictionary codes}}
      %keep = meld.call @lt(%a, %b)
          : (!meld.dict_string<"country">, !meld.dict_string<"country">) -> i1
      meld.yield %keep : i1
    }
    %p = meld.project %kept {
    ^bb0(%a: !meld.dict_string<"country">, %b: !meld.dict_string<"country">):
      meld.yield %a : !meld.dict_string<"country">
    } : !meld.relation<!meld.dict_string<"country">>
    meld.yield %p : !meld.relation<!meld.dict_string<"country">>
  }
}

// -----

// Two domains number their strings separately, so equal codes say nothing
// about equal strings.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["country"] {
    %t = meld.named_table ["t"] columns ["a", "b"]
        : !meld.relation<!meld.dict_string<"country">, !meld.dict_string<"product">>
    %kept = meld.filter %t {
    ^bb0(%a: !meld.dict_string<"country">, %b: !meld.dict_string<"product">):
      // expected-error @+1 {{no lowering for 'equal' over dictionary codes}}
      %keep = meld.call @eq(%a, %b)
          : (!meld.dict_string<"country">, !meld.dict_string<"product">) -> i1
      meld.yield %keep : i1
    }
    %p = meld.project %kept {
    ^bb0(%a: !meld.dict_string<"country">, %b: !meld.dict_string<"product">):
      meld.yield %a : !meld.dict_string<"country">
    } : !meld.relation<!meld.dict_string<"country">>
    meld.yield %p : !meld.relation<!meld.dict_string<"country">>
  }
}

// -----

// A code is a position and not a quantity.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @add in @arithmetic "add:i32_i32"

  meld.root names ["country"] {
    %t = meld.named_table ["t"] columns ["a", "b"]
        : !meld.relation<!meld.dict_string<"country">, !meld.dict_string<"country">>
    %p = meld.project %t {
    ^bb0(%a: !meld.dict_string<"country">, %b: !meld.dict_string<"country">):
      // expected-error @+1 {{no lowering for 'add' over dictionary codes}}
      %both = meld.call @add(%a, %b)
          : (!meld.dict_string<"country">, !meld.dict_string<"country">)
          -> !meld.dict_string<"country">
      meld.yield %both : !meld.dict_string<"country">
    } : !meld.relation<!meld.dict_string<"country">>
    meld.yield %p : !meld.relation<!meld.dict_string<"country">>
  }
}

// -----

// HAVING is the same answer: a filter above an aggregation reads the
// groups, and a unit has none to read — it has the running totals of the
// fragments it was handed, which are not what any group came to until every
// call is in.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @gt in @arithmetic "gt:fp64"

  meld.root names ["key", "total"] {
    %t = meld.named_table ["t"] columns ["k", "x"]
        : !meld.relation<i64, !meld.nullable<f64>>
    %grouped = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: !meld.nullable<f64>):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: !meld.nullable<f64>):
      %total = meld.measure all @sum(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>

    // expected-error @+1 {{no lowering for this relational operation}}
    %big = meld.filter %grouped {
    ^bb0(%k: i64, %total: !meld.nullable<f64>):
      %zero = meld.literal 0.000000e+00 : f64
      %keep = meld.call @gt(%total, %zero)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }
    meld.yield %big : !meld.relation<i64, !meld.nullable<f64>>
  }
}

// -----

// A narrowing cast can fail, and its failure behaviour is not something the
// lowering may assume away.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %p = meld.project %t {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for a cast from 'f64' to 'i64'}}
      %narrowed = meld.cast %x : f64 to i64 failure error
      meld.yield %narrowed : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// -----

// A narrower integer is lowered with a check where a value that does not fit
// fails the run. Where it would answer NULL instead, it is refused.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{no lowering for a cast from 'i32' to '!meld.nullable<i8>'}}
      %narrowed = meld.cast %x : i32 to !meld.nullable<i8> failure return_null
      meld.yield %narrowed : !meld.nullable<i8>
    } : !meld.relation<!meld.nullable<i8>>
    meld.yield %p : !meld.relation<!meld.nullable<i8>>
  }
}

// -----

// A narrower integer is lowered with a check where a value that does not fit
// fails the run. Where it would answer NULL instead, it is refused.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{no lowering for a cast from 'i32' to '!meld.nullable<i8>'}}
      %narrowed = meld.cast %x : i32 to !meld.nullable<i8> failure return_null
      meld.yield %narrowed : !meld.nullable<i8>
    } : !meld.relation<!meld.nullable<i8>>
    meld.yield %p : !meld.relation<!meld.nullable<i8>>
  }
}
