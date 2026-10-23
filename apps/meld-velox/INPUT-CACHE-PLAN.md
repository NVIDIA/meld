# Input caching under Presto

Meld keeps the columns it has read, on the host and on the GPU, so that a query reading
them again starts with its data already in place. Under meld-velox, inside Presto's native
worker, neither cache ever hits. This document says why, what was considered, and what is
to be built. Nothing here is built yet.

---

## 1. Current behavior

Meld has two input caches and two code caches, all process-wide:

| Cache | Where | Keyed by |
|---|---|---|
| `NativeCodeCache` | `lib/Execution/JitEngine.cpp` | the optimization level and the lowered unit's text |
| `PtxCache` | `lib/Execution/PtxCompiler.cpp` | the same, plus the GPU architecture |
| `HostFragmentCache` | `lib/Execution/FragmentCache.cpp` | the buffers, offset, length and type of a column with a non-zero offset, which it copies to row zero |
| `DeviceFragmentCache` | `lib/Execution/CudaDevice.cpp` | the identity of the host `arrow::Buffer` it copied, which it holds |

The code caches work under meld-velox. Measured with `meld-velox-run --repeat`, the first
call takes 36–47 ms on the CPU and about 200 ms on the GPU, and later calls about 10 ms.
Those 10 ms are a fixed cost per call: every call still parses the plan text and runs the
lowering pipeline, because the code cache is keyed on the lowered unit. A run over 300k rows
adds only about 5 ms to that. This cost is a separate problem (§7) from the one this
document is about.

The input caches miss because there is nothing to recognise. Each call imports its batches
through the Arrow C data interface, which makes new `arrow::Buffer` objects every time.
Worse, the memory behind them is new as well. Velox's scan builds new vectors for every
query: the tpch connector regenerates its rows, and the Hive connector decodes Parquet
again. Velox's `AsyncDataCache` keeps file bytes, not decoded vectors. One address may even
hold different rows later.

Meld's own runs hit because Meld owns the table: `meld-run` and `meld-server --table` load
it once and hand the same buffers to every query. So the cache can only hit under Presto in
one of two ways. Either the host names the data by something that stays the same across
queries, or Meld reads the data itself.

## 2. Alternatives

| Option | Saves | Verdict |
|---|---|---|
| Velox names each batch (file, version, range, column) through the C interface | the copy to the GPU only; Velox still scans and decodes on the CPU | a small change with a small payoff |
| **Meld reads the Parquet itself and keeps what it decoded** | the scan, the decode and the copy | **chosen (phase A)** |
| **The same, in a separate long-lived process** | as above, plus isolation from `presto_server` | **follows A (phase B)**; doesn't help by itself if rows still cross the boundary |
| Key by address, holding Velox's buffers | nothing with tpch or Hive, whose memory is new every query | only for an in-memory connector, which the native worker lacks |
| Hash the bytes | about as much as hashing costs | not worth it |
| Cache partial-aggregation answers by plan and split | everything, for an exact repeat | misses when a literal changes; a different cache |

The tpch catalog can never hit, whatever is built: its rows are generated on every scan.
This work needs a Hive catalog over Parquet files.

## 3. Layering

The Parquet reader and its cache go in an **optional library next to core**, not in core
and not in the Velox app.

- **Not in the Velox app,** because phase B's daemon needs the same reader and cache, and
  because the reader has nothing to do with Velox: file in, Arrow out. Kept apart, it can be
  tested with `meld-run` in lit, without a cluster.
- **Not in core,** because Parquet brings Arrow's Parquet library, Thrift and the
  compression codecs. `lib/Execution` must not depend on it.

Proposed: `lib/Storage` with `include/meld/Storage`, built when `MELD_ENABLE_PARQUET` is on.
Apps opt in. `libmeld-velox` links it statically and hides it, as it does Arrow now, using
`--exclude-libs` under `MELD_ARROW_STATIC` (see `apps/meld-velox/CMakeLists.txt`).

**The scan stays logical.** `DESIGN.md` §1.1 says connector handles and file splits are
attached by a backend's lowering and never written into the dialect. So the plan text
doesn't change: it still says `meld.named_table ["velox", "input"] columns [...]`. What
changes is what that name is bound to at run time. Today it's an `arrow::Table` in
`RunPlan`'s table map. With this change it can also be a list of file ranges, which the
storage library turns into a table out of its cache.

## 4. Phase A: in-process Parquet scan

### 4.1 Storage library

- **Reading.** Open a Parquet file, pick the row groups that belong to a split, and decode
  the columns the plan reads into Arrow, with the types `toArrowSchema` gives. A schema
  mismatch is an error from the check, so Velox keeps the scan.
- **Which row groups a split owns.** This must match Velox's rule exactly, or rows are
  counted twice or not at all when a file is split. Velox's Parquet reader assigns a row
  group to the split that contains the row group's starting offset. Confirm this in
  `velox/dwio/parquet/reader` before relying on it, and test splits that cut a file in
  several places.
- **The cache.** Decoded columns, keyed by path, file version, row group, column and Arrow
  type, with an LRU budget.
  - The file version must be in the key, or a rewritten file is answered from stale rows.
    Use size and modification time for local files, and the etag or generation for object
    stores.
  - Loading is single-flight: two drivers asking for the same row group wait for one decode.
  - The cache returns the same `arrow::Buffer` objects every time. That alone makes
    `DeviceFragmentCache` hit, unchanged. A row group cut into several fragments has slices
    with non-zero offsets, which go through `HostFragmentCache`'s row-zero copy. That copy is
    cached too, so it stays the same buffer, but only if the host fragment cache's budget is
    non-zero. Check this path explicitly.
- **Pruning (later).** Skip row groups using Parquet's statistics and the plan's filter. The
  first version reads every row group in the split.

### 4.2 C interface (ABI version 3)

- A run that takes splits instead of batches, for example:
  `meld_velox_run_splits(plan, plan_length, options, splits, count, answer_schema, answer, error)`.
  A `MeldVeloxSplit` carries the path, the start and length in bytes, the file's size, and
  its version.
- The check takes the file's schema, or the first split, so that it can refuse a plan whose
  columns the file doesn't have.
- `MeldVeloxOptions` gains the cache budgets. They are process-wide in Meld
  (`HostFragmentCache::setBudget`, `DeviceFragmentCache::setBudget`), so the first caller's
  value or a worker-level setting wins. Decide which.
- The batch call stays as it is, for plans over anything that isn't Parquet.

### 4.3 Velox integration

Today `MeldDriverAdapter` replaces the operators from the first filter or projection above
the source through the partial aggregation (`MeldDriverAdapter.cpp`, around line 60), and
leaves the source in place. The new path also replaces the `TableScan`:

- **A source operator.** `MeldScanOperator` takes splits from the task the way `TableScan`
  does, converts each `HiveConnectorSplit` to a `MeldVeloxSplit`, and runs the plan over a
  number of splits per call. The number is a configuration setting, the counterpart of
  `meld.rows-per-run`.
- **What is refused at first,** leaving the `TableScan` in place:
  - formats other than Parquet;
  - partition-key columns, whose values come from the path rather than the file;
  - remaining filters and subfield filters that the plan writer can't express;
  - bucketing and delete files;
  - schema evolution, where the table's and the file's columns differ.
- **The plan writer** gets the scan's columns from the `TableScanNode`'s assignments, and
  its pushed-down filters as a `meld.filter`.
- **Fallback.** If `meld_velox_check` refuses, the driver is left alone, as now.

### 4.4 Memory management

The cache's memory is outside Velox's memory manager, so Velox doesn't see it when deciding
to spill or reject queries. It needs its own fixed budgets, as worker configuration:
`meld.host-cache-bytes` and `meld.device-cache-bytes`. It also needs a way to empty the
cache, at least for tests.

### 4.5 Tests

1. **lit, no Presto.**
   - `meld-run` binds a table to a Parquet file and to a list of byte ranges.
   - Answers are checked against the CSV runs, with splits cut in several places.
   - A second run in the same process hits the cache. Show this with a counter the tool
     prints, along the lines of the existing fragment-cache tests such as
     `gpu-fragment-cache.mlir`.
   - A file rewritten between runs is re-read.
2. **`meld-velox-run`** takes `--split path:start:length` and calls the new entry point.
3. **Presto.**
   - Add a Hive catalog on the local file system with a file metastore.
   - Copy sf1 into it with `CREATE TABLE hive.tpch.lineitem WITH (format = 'PARQUET') AS
     SELECT * FROM tpch.sf1.lineitem`, so that Velox writes files it can read back.
   - Check Q6 (123141078.2283 at sf1) and the group-by checksum (10000 groups, 3489491
     rows) against `worker-nomeld`.
   - Time the first query and repeats, on the CPU and the GPU.

### 4.6 Prerequisites

Arrow's Parquet library isn't installed here. The machine has Arrow 23.0.1 from Debian
packages (`libarrow-dev 23.0.1-9`). `libparquet-dev 23.0.1-9` is available from the same
apt repository, but installing it needs sudo. It must also provide `libparquet.a` and a
static Thrift for `MELD_ARROW_STATIC` builds; check that once it's installed. The fallback
is building Arrow 23.0.1 with `ARROW_PARQUET=ON` into a local prefix.

## 5. Phase B: out-of-process service

A long-lived Meld daemon per node that owns the storage cache and the GPU. Velox sends a
plan and its splits, and gets back the partial aggregation's answer, which is small. Since
no rows cross the boundary, the cost of talking to another process is per call, not per row.

**What it adds over A:**
- **Isolation.** No Arrow 18/23 conflict, no `-Bsymbolic`, no LZ4 risk, and a Meld crash
  doesn't take the worker down.
- **Sharing.** One process owns the GPU and the cache for every worker on the node.
- **Persistence.** The cache survives worker restarts.

**How:**
- **Keep the C interface as the seam.** A small client library implements the same
  `meld_velox_*` entry points by forwarding them to the daemon, so the Velox half doesn't
  change. The daemon calls the real library.
- **Keep the client tiny.** It runs inside `presto_server`, so it must not bring gRPC,
  Protobuf or Arrow, all of which `presto_server` has its own versions of. Use a Unix socket
  with Arrow IPC framing written by hand or with nanoarrow, and not Flight. The daemon itself
  can use anything; `meld-server` already speaks Flight SQL.
- **Failure.** If the daemon is down, the check fails, and Velox runs the plan. A daemon
  that dies during a run fails that query. Cancellation needs a message of its own.

## 6. Implementation order

1. Get Parquet (§4.6).
2. `lib/Storage`: the reader, row-group assignment and the cache, with `meld-run` binding
   and lit tests (§4.1, §4.5 step 1).
3. ABI version 3 and `meld-velox-run --split` (§4.2).
4. The Hive catalog in `/data/asuhan/presto-cluster` and the sf1 Parquet copy, so there is
   something to compare against before the operator exists.
5. `MeldScanOperator` and the plan writer's scan (§4.3).
6. Measure, then decide on phase B.

## 7. Related work

- **The fixed 10 ms per call.** Keep compiled plans in the library, keyed by plan text, so a
  repeat call skips parsing and lowering as well as code generation. This needs Meld to make
  running an already-compiled plan public. `compilePlan` and `runCompiledPlan` in
  `lib/Execution/RunPlan.cpp` exist but are internal. It matters more once the scan is
  Meld's, because then nothing else is left in a call.
- **cuDF and grouped aggregation.** The cuDF path refuses grouped aggregations, so with
  `meld.target=cudf` only ungrouped plans reach Meld.
