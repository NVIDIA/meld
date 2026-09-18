# Meld

A modular JIT compiler and execution runtime for data analytics. Meld consumes Substrait plans,
represents them in an MLIR dialect, and runs them on NVIDIA GPUs and on x86-64 / ARM64 CPUs.

The design is in [DESIGN.md](./DESIGN.md).
[CUDF-JIT-DISAGGREGATION.md](./CUDF-JIT-DISAGGREGATION.md) defines the `meld` dialect and how its
plans run on cuDF; [CUDF-DIALECT-PLAN.md.md](./CUDF-DIALECT-PLAN.md) tracks the order of that work.

## Status

Early. The `meld` dialect has its types, a plan with its declarations and roots, a logical scan, a
filter and a projection, and the expressions that go inside them: literals, function calls, casts
and conditionals. Aggregation, joins, sorting and the Substrait importer are still to come, and
nothing executes a plan yet.

## Building

Meld builds out of tree against an installed LLVM and MLIR. On Ubuntu with the `llvm-dev` and
`libmlir-dev` packages:

```bash
cmake -G Ninja -B build \
  -DMLIR_DIR=/usr/lib/llvm-21/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

`MLIR_DIR` locates `MLIRConfig.cmake`, which in turn locates the matching LLVM. Any LLVM 21
installation works; adjust the path to match.

## Testing

```bash
cmake --build build --target check-meld
```

The tests are lit and FileCheck tests under [test/](./test), driven by the `lit` from the same LLVM
installation.

## Licence

Apache 2.0, in [LICENSE](./LICENSE). Meld adapts code from Apache-2.0-licensed projects, noted at
the point of use.
