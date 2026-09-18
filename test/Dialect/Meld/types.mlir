// The dialect has no operations yet, so the types are exercised where a type
// can still stand alone: as an attribute on the module.

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: temporal
module @temporal attributes {meld.probe = [
  // CHECK-SAME: !meld.date
  !meld.date,
  // CHECK-SAME: !meld.timestamp<s>, !meld.timestamp<ms>,
  // CHECK-SAME: !meld.timestamp<us>, !meld.timestamp<ns>
  !meld.timestamp<s>, !meld.timestamp<ms>, !meld.timestamp<us>,
  !meld.timestamp<ns>
]} {}

// CHECK-LABEL: nullable
module @nullable attributes {meld.probe = [
  // CHECK-SAME: !meld.nullable<i1>, !meld.nullable<i8>, !meld.nullable<i16>,
  // CHECK-SAME: !meld.nullable<i32>, !meld.nullable<i64>
  !meld.nullable<i1>, !meld.nullable<i8>, !meld.nullable<i16>,
  !meld.nullable<i32>, !meld.nullable<i64>,
  // CHECK-SAME: !meld.nullable<f32>, !meld.nullable<f64>
  !meld.nullable<f32>, !meld.nullable<f64>,
  // CHECK-SAME: !meld.nullable<!meld.date>, !meld.nullable<!meld.timestamp<us>>
  !meld.nullable<!meld.date>, !meld.nullable<!meld.timestamp<us>>
]} {}

// CHECK-LABEL: rows
module @rows attributes {meld.probe = [
  // A row with no fields: the key row of an aggregate with no grouping keys.
  // CHECK-SAME: !meld.row<>
  !meld.row<>,
  // CHECK-SAME: !meld.row<!meld.nullable<f64>, f64, !meld.nullable<f64>, !meld.date>
  !meld.row<!meld.nullable<f64>, f64, !meld.nullable<f64>, !meld.date>
]} {}

// CHECK-LABEL: relations
module @relations attributes {meld.probe = [
  // CHECK-SAME: !meld.relation<>
  !meld.relation<>,
  // CHECK-SAME: !meld.relation<!meld.nullable<f64>>
  !meld.relation<!meld.nullable<f64>>,
  // CHECK-SAME: !meld.relation<!meld.nullable<f64>, f64, !meld.date>
  !meld.relation<!meld.nullable<f64>, f64, !meld.date>
]} {}
