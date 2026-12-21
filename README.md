# Meld

A modular JIT compiler and execution runtime for data analytics. Meld consumes Substrait plans,
represents them in an MLIR dialect, and runs them on NVIDIA GPUs and on x86-64 / ARM64 CPUs.

[CUDF-JIT-DISAGGREGATION.md](./CUDF-JIT-DISAGGREGATION.md) defines the `meld` dialect and how its
plans run on cuDF; [CUDF-DIALECT-PLAN.md](./CUDF-DIALECT-PLAN.md) tracks the order of that work.

[COMPRESSION.md](./COMPRESSION.md) plans decoding compressed columns inside Meld's units, and
compiling their encoders.

[DESIGN.md](./DESIGN.md) is more of a broad vision document than a concrete plan, at least for now.

## Status

Meld is under active development and experimental: the dialect, the runtime interfaces and the
command-line options still change without notice. Support is best effort, and contributions are
welcome; see [Support and contributions](#support-and-contributions).

Early, but it runs queries, on a CPU and on a GPU. A plan that scans a table, filters it, projects
it, aggregates it with grouping or without, and puts the answer in order and takes a page of it,
runs over Arrow inputs by three routes that agree — TPC-H Q6 in
[test/Execution](./test/Execution) answers the same on all of them. A join whose condition makes
the two sides agree on a key runs off a hash table; any other runs as nested loops, which is the
join that always works and never the fast one.

What is there:

- the `meld` dialect: types, a plan with its declarations and roots, a logical scan, a filter, a
  projection, an aggregation, a cross join, a sort and a fetch, and the expressions that go inside
  them — literals, function calls, casts, conditionals and measures;
- a lowering that fuses a scan, its filters, its projections and an aggregation into one function
  over rows, taking a start and a stride so that the same body serves a CPU thread and a GPU lane.
  One call of it reads many fragments of an input table rather than one, so a table is a launch and
  not a launch per record batch: the rows go on landing after one another and the running totals go
  on adding up, which is what leaves nothing to reduce afterwards where one call saw everything;
- a join, as the loops that pair the rows: the second table's fragments and rows inside the first's,
  so that the body sees every pairing exactly once. An inner join is that with the condition as a
  filter above it, fusing into the innermost loop as any other filter fuses into a scan's, so there
  is no join lowering to speak of and nothing in the generated code marks these loops as a join's.
  Only the first table is fragmented between the calls of a unit; every other goes to each call
  whole, because a row of it may pair with a row of any fragment of the first. Nested loops are the
  join that always works and never the fast one, and they are what a join falls back to when
  nothing about its condition can be read as rows agreeing on a key;
- a hash join as that and nothing more: a filter above a pairing, read for the equalities it
  insists on. The rows of the table named on one side go into buckets by those columns, and the
  loops over that side become one loop over the bucket the other side's row lands in. The filter
  stays as written and still runs over every pair, so a bucket only has to hold every row that
  could match. The table is built on the host, once a run, and on a GPU crosses the bus rather
  than being built there. An input reached by key is then allowed its fullest bucket rather than
  its whole length, which is what lets the answer be sized;
- a grouped aggregation over a hash table the output buffers themselves are: a slot is a row of the
  answer, its key columns hold the group's keys and its measure columns the running totals, and
  what a call answers with is the table with the free slots squeezed out. The loop says what a
  row's keys came to and asks [lib/Runtime](./lib/Runtime) which slot they belong in, the code a
  compiled plan calls rather than carries: finding a slot does not depend on the plan, so it is not
  generated, while folding the row into it is arithmetic on a typed value and stays in the loop.
  The same holds on a GPU, where the one table is shared by every lane of the launch: the runtime is
  compiled to device PTX from that same source, and what differs there — taking a slot with an
  atomic instead of a bit — is the only thing inside it that does;
- a JIT over MLIR's ORC-backed engine, and a runtime that hands the compiled code Arrow buffers
  directly, deals a table's fragments out among the calls that are to read them, runs those in
  parallel and folds the running totals they leave behind — by group, and ordered by the keys, so
  that how the input was split decides nothing about the answer. Compiled code is kept by the text
  of the units it was compiled from, so a plan that lowers to units already compiled in this
  process runs that code rather than compiling it again — the machine code on a CPU, and on a GPU
  both the PTX and the image assembled from it;
- the values a query is written with left out of the code that uses them. Compiling a plan answers
  with a buffer of its literals as well as its units, and a unit loads each value once, above its
  loops, from the offset it was compiled with. Every literal goes this way, a date filtered on and
  the `42` of `SELECT x + 42` alike, and so does the code a string encodes to, so two queries
  differing only in their values are the same units and the second finds its code compiled;
- fragment columns kept where they were last wanted, so that a query reading rows another query
  has already laid out in host memory, or already copied onto a card, finds them rather than making
  them again. A column crosses the bus once instead of once a launch, and what a card holds outlives
  the run of the plan that put it there, because the point of it is the run after. A fragment is
  found by the Arrow buffers its rows were read out of rather than by any name, so nothing has to be
  trusted about what a table was called or where it came from, and a buffer is held for as long as a
  copy of it is: the address of a freed buffer is an address the next one may be given, and a cache
  that answered for that would answer with the wrong column. Each memory holds a budget's worth —
  a share of itself, or what `--fragment-cache-bytes` and `--gpu-fragment-cache-bytes` say — and
  drops what it has gone longest without being asked for to stay within it. The budget is a ceiling
  on what is kept rather than room denied to a query: an allocation that finds none takes it back
  from the cache a column at a time, failing only once there is nothing left to take, so a card can
  be most of a cache and still run a query that wants all of it. Nothing is dropped out from under
  a launch; `--print-fragment-cache` says what was found and what had to be made;
- ORDER BY, with every key's own ASC or DESC and NULLS FIRST or NULLS LAST, and LIMIT with its
  OFFSET. A sort needs every row before it can place one, so it is no part of a unit: the runtime
  reads the ordering off the plan and applies it to the assembled answer, with Arrow's compute
  kernels or with cuDF's sort. Those are engineered primitives and a sort written here would not
  be, which is the whole of why this is a call and not a loop. A key held as dictionary codes is
  ordered as the strings it stands for, because the answer is decoded before it is ordered —
  except on cuDF, which orders before there is an answer to decode and says so.

## Where a plan runs

`--target` chooses, and the answer does not depend on the choice.

- `cpu`, the default: Meld's own code on this machine's cores, a thread to a share of the table's
  fragments.
- `gpu`: the same code compiled to PTX, one lane per stride, and every fragment a card is to read
  in one launch of it — which fragments those are a card is told by hashing where each one came
  from, so the same file is always read by the same card. The loop body is the same; a CPU
  thread is told which rows to run and a GPU lane works it out from where in the grid it is.
  `--gpu-block-size` and `--gpu-grid-size` shape the launch, and `--print-ptx` shows what was
  compiled without needing a GPU to look at it.
- `cudf`: not Meld's code at all, but cuDF's kernels — a filter becomes a mask and a gather, an
  aggregate a reduction, and a grouped one cuDF's groupby; a pairing is its cross join, and one a
  filter narrows by key its hash join.

A filter on the GPU answers with the same rows as one on the CPU but not in the same order: lanes
claim their output rows as they reach them, and nothing decides which lane gets there first. An
ORDER BY over those rows still answers the same on every target where it leaves no two of them
equal, which is what a sort can be asked to settle; where it does leave two equal, what decides
which comes first is the order they arrived in, and that is the one thing a card does not fix. A
grouped aggregation does answer in the same order, because the same keys hash to the same slots,
but the table underneath is shared where the CPU's is not. A CPU thread has its own table to
itself and pays nothing for company it does not have: it takes a slot by setting a bit, and folds a
measure by reading it, folding and writing it back. Every lane of a launch reaches into the one
table, so a slot there is taken with a single atomic and a measure folded with another. The runtime
is compiled a second time for that, to device PTX, and linked into the plan when it is loaded: by
nvJitLink from the toolkit whose `nvcc` compiled it, where the build finds one there, and by the
driver otherwise. The driver assembles PTX only up to its own toolkit's version, so a build without
nvJitLink needs a driver at least as new as that `nvcc`.

Three kinds of machine build Meld and pass its tests: one with no GPU, one with a GPU but no cuDF,
and one with both. `MELD_ENABLE_NVPTX`, `MELD_ENABLE_CUDA` and `MELD_ENABLE_CUDF` are each detected
and each overridable, and a test that needs a backend the build does not have is reported
unsupported rather than failing. Compiling a plan for a GPU is separated from running it, because
the first needs only LLVM's NVPTX target: a machine with no GPU can still compile a plan for one
and check what comes out.

## Running a plan

```bash
build/bin/meld-run test/Execution/tpch-q6.mlir \
  --table tpch.lineitem=test/Execution/Inputs/lineitem.csv
```

A plan states the type of every column it reads, so an input file only has to supply values: CSV
works as well as Arrow IPC, which keeps test fixtures readable. A file may hold more columns than
the plan reads and hold them in another order, and it is read once per `--table` however many of
the plan's roots read it: each root is handed the columns it names, in the order it names them.
A plan comparing a dictionary-encoded column against a string needs the dictionary as well, since
the file holds codes rather than strings: `--dictionary <domain>=<path>` binds one from a file of
its strings, one to a line.

`--encode <table>.<column>=<scheme>` encodes a column, once it is read, by a `codec.scheme` from
the file `--codec-schemes` names, and the plan then reads that column encoded
(`COMPRESSION.md` §6). A fragment of an encoded column starts at a chunk, so `--chunk-rows` is
rounded down to whole chunks.

On the gpu target, `--device-inputs` copies the tables to the GPU before running, as a caller
that already holds its columns there would bind them (`COMPRESSION.md` §9.5).

`--chunk-rows` splits the input into fragments, and `--jobs` says how many calls of a unit the CPU
target runs a table in, each over a share of them; neither changes the answer. `meld-opt
--meld-to-execution-unit` prints the code a plan compiles to, and
`--meld-to-execution-unit=target=gpu` the code it compiles to for a GPU.

The code carries the name of what it was emitted for, which MLIR prints only when asked:
`--mlir-use-nameloc-as-prefix` names values after it, so a field read comes out as
`%lineitem.l_discount` and the folds of a three-measure aggregation as `%sum`, `%count` and `%min`,
rather than as a run of numbered calls. `--mlir-print-debuginfo` shows the location under each
name, which leads back to the operation in the plan that asked for the code: the scan a column was
named on, or the measure a total answers for. Constants are left to name themselves, since `%c1_i64`
already says more than the name of whatever happens to need it.

A plan with two roots over one table is two queries as far as the fragment caches are concerned,
and `--print-fragment-cache` shows the second finding what the first left:

```bash
build/bin/meld-run test/Execution/fragment-cache.mlir --target gpu \
  --table tpch.lineitem=test/Execution/Inputs/lineitem-returns.csv \
  --chunk-rows 2 --print-fragment-cache
```

`--fragment-cache-bytes 0` and `--gpu-fragment-cache-bytes 0` keep nothing, and answer the same.

## Building

Meld builds out of tree against an installed LLVM and MLIR, and against Arrow and its compute
kernels, which are a library of their own out of the same Arrow installation. On Ubuntu with the
`llvm-dev`, `libmlir-dev` and `libarrow-dev` packages:

```bash
cmake -G Ninja -B build \
  -DMLIR_DIR=/usr/lib/llvm-21/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

`MLIR_DIR` locates `MLIRConfig.cmake`, which in turn locates the matching LLVM. Any LLVM 21
or later installation works; adjust the path to match.

Running plans on a GPU additionally needs the CUDA driver and its headers, which the build looks
for and does without if they are not there. cuDF is most easily had as a wheel, whose libraries
CMake has to be pointed at:

```bash
uv venv --python 3.14 && uv pip install --extra-index-url https://pypi.nvidia.com libcudf-cu13
packages=$PWD/.venv/lib/python3.14/site-packages
cmake -G Ninja -B build \
  -DMLIR_DIR=/usr/lib/llvm-21/lib/cmake/mlir \
  -DCMAKE_PREFIX_PATH="$packages/libcudf/lib64/cmake;$packages/librmm/lib64/cmake;\
$packages/librmm/lib64/rapids/cmake;$packages/libkvikio/lib64/cmake;\
$packages/rapids_logger/lib64/cmake;$packages/nvidia/libnvcomp/lib64/cmake"
```

The configuration reports which of the three it found, and `-DMELD_ENABLE_CUDF=OFF` and its
siblings turn any of them off.

## Testing

```bash
cmake --build build --target check-meld
```

The tests are lit and FileCheck tests under [test/](./test), driven by the `lit` from the same LLVM
installation. The GPU and cuDF tests mostly run the very plans the CPU tests run, with `--target`
changed and the same expectations, so that a backend disagreeing with the others is a failure.

## Support and contributions

- Bug reports: [GitHub Issues](https://github.com/NVIDIA/meld/issues), using the bug report form.
- Questions and support: [GitHub Issues](https://github.com/NVIDIA/meld/issues).
- Feature requests: [GitHub Issues](https://github.com/NVIDIA/meld/issues), using the feature
  request form.
- Response expectations: requests are reviewed on a best-effort basis; response times vary.
- Contribution scope: bug fixes, tests, documentation and features are welcome; open an issue
  before starting a large change.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the project's contribution policy and participation
guidance. All project participants must follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Do not report security vulnerabilities through public GitHub issues. See [SECURITY.md](SECURITY.md)
for the reporting path.

## Licence

The Apache License, Version 2.0, in [LICENSE](./LICENSE). Meld adapts code from the LLVM Project and Presto, which is
listed, with its copyright and licence, in [THIRD-PARTY-NOTICES.md](./THIRD-PARTY-NOTICES.md).

## Notice and disclaimer

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
