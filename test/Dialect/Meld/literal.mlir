// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: booleans
module @booleans {
  // CHECK: meld.literal true
  %true = meld.literal true
  // CHECK: meld.literal false
  %false = meld.literal false
}

// CHECK-LABEL: integers
module @integers {
  // CHECK: meld.literal 1 : i8
  %a = meld.literal 1 : i8
  // CHECK: meld.literal 2 : i16
  %b = meld.literal 2 : i16
  // CHECK: meld.literal 3 : i32
  %c = meld.literal 3 : i32
  // CHECK: meld.literal 24 : i64
  %d = meld.literal 24 : i64
  // CHECK: meld.literal -1 : i64
  %e = meld.literal -1 : i64
}

// CHECK-LABEL: floats
module @floats {
  // CHECK: meld.literal 5.000000e-02 : f64
  %low = meld.literal 0.05 : f64
  // CHECK: meld.literal 7.000000e-02 : f64
  %high = meld.literal 0.07 : f64
  // CHECK: meld.literal 2.400000e+01 : f64
  %limit = meld.literal 24.0 : f64
  // CHECK: meld.literal 1.500000e+00 : f32
  %f = meld.literal 1.5 : f32
}

// A date is written as the date, and held as the count of days from
// 1970-01-01 that `!meld.date` is.
// CHECK-LABEL: dates
module @dates {
  // CHECK: meld.literal #meld.date<"1994-01-01">
  %from = meld.literal #meld.date<"1994-01-01">
  // CHECK: meld.literal #meld.date<"1995-01-01">
  %to = meld.literal #meld.date<"1995-01-01">
  // CHECK: meld.literal #meld.date<"1970-01-01">
  %epoch = meld.literal #meld.date<"1970-01-01">
  // CHECK: meld.literal #meld.date<"1969-12-31">
  %before = meld.literal #meld.date<"1969-12-31">
  // The leap day a year the calendar's hundred-year rule skips does have.
  // CHECK: meld.literal #meld.date<"2000-02-29">
  %leap = meld.literal #meld.date<"2000-02-29">
}

// A dictionary-encoded string is written as the string, since the code it
// stands for depends on the dictionary bound to the domain.
// CHECK-LABEL: dictionary_codes
module @dictionary_codes {
  // CHECK: meld.literal #meld.dict_string<"country", "ALGERIA">
  %algeria = meld.literal #meld.dict_string<"country", "ALGERIA">
  // Two domains are two namespaces; the same string is a different literal
  // in each.
  // CHECK: meld.literal #meld.dict_string<"product", "ALGERIA">
  %product = meld.literal #meld.dict_string<"product", "ALGERIA">
  // CHECK: meld.literal #meld.dict_string<"country", "">
  %empty = meld.literal #meld.dict_string<"country", "">
}

// NULL is its own operation, at whatever nullable type it stands in for.
// CHECK-LABEL: nulls
module @nulls {
  // CHECK: meld.null : !meld.nullable<f64>
  %a = meld.null : !meld.nullable<f64>
  // CHECK: meld.null : !meld.nullable<i1>
  %b = meld.null : !meld.nullable<i1>
  // CHECK: meld.null : !meld.nullable<!meld.date>
  %c = meld.null : !meld.nullable<!meld.date>
}
