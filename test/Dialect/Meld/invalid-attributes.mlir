// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// Substrait's UNSPECIFIED failure behaviour has no spelling here: a cast that
// does not say what a failure does cannot be run without guessing.
// expected-error @+2 {{to be one of: error, return_null}}
// expected-error @+1 {{failed to parse Meld_CastFailureBehaviorAttr parameter 'value'}}
module attributes {meld.probe = #meld.cast_failure<unspecified>} {}

// -----

// Nor does Substrait's own name for the behaviour that raises one.
// expected-error @+2 {{to be one of: error, return_null}}
// expected-error @+1 {{failed to parse Meld_CastFailureBehaviorAttr parameter 'value'}}
module attributes {meld.probe = #meld.cast_failure<throw_exception>} {}
