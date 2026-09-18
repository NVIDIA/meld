# Meld

A modular JIT compiler and execution runtime for data analytics. Meld consumes Substrait plans,
represents them in an MLIR dialect, and runs them on NVIDIA GPUs and on x86-64 / ARM64 CPUs.

The design is in [DESIGN.md](./DESIGN.md).
[CUDF-JIT-DISAGGREGATION.md](./CUDF-JIT-DISAGGREGATION.md) defines the `meld` dialect and how its
plans run on cuDF; [CUDF-DIALECT-PLAN.md.md](./CUDF-DIALECT-PLAN.md) tracks the order of that work.

## Status

Early, but it runs queries. A plan that scans a table, filters it, projects it and aggregates it
with no grouping compiles to machine code and executes over Arrow inputs, including TPC-H Q6 in
[test/Execution](./test/Execution). Joins, sorting, grouped aggregation, the GPU backend and the
Substrait importer are still to come.

What is there:

- the `meld` dialect: types, a plan with its declarations and roots, a logical scan, a filter, a
  projection and an aggregation, and the expressions that go inside them — literals, function
  calls, casts, conditionals and measures;
- a lowering that fuses a scan, its filters, its projections and a global aggregation into one
  function over rows, taking a start and a stride so that the same body serves a CPU thread and a
  GPU lane;
- a JIT over MLIR's ORC-backed engine, and a runtime that hands the compiled code Arrow buffers
  directly, runs a table's chunks in parallel and folds the running totals they leave behind.

## Running a plan

```bash
build/bin/meld-run test/Execution/tpch-q6.mlir \
  --table tpch.lineitem=test/Execution/Inputs/lineitem.csv
```

A plan states the type of every column it reads, so an input file only has to supply values: CSV
works as well as Arrow IPC, which keeps test fixtures readable. `--chunk-rows` splits the input
into the chunks that run in parallel, and `--jobs` says how many run at once; neither changes the
answer. `meld-opt --meld-to-execution-unit` prints the code a plan compiles to.

## Building

Meld builds out of tree against an installed LLVM and MLIR, and against Arrow. On Ubuntu with the
`llvm-dev`, `libmlir-dev` and `libarrow-dev` packages:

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
