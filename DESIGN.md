# Meld — A Modular JIT Compiler and Execution Runtime for Data Analytics

**Status:** Draft design, v0.1

**Scope:** single-node, multi-GPU + multi-core CPU, Substrait in, Arrow out

**Working name:** *Meld* (to meld is to blend separate things into one whole — the project is about
fusing operators into single kernels of execution). Placeholder; rename freely.

## 0. Reader's guide

This document is deliberately long. It describes an ambitious end state, but it is organized so
that the first three sections tell you what we are building, sections 4–14 are the technical
design, and section 15 is a milestone plan sized for **1–2 engineers over 12–18 months** with an
explicit *minimum credible path* if things slip.

**Status of each part.** An ambitious document should say which of it is a commitment:

| | Meaning | Where |
|---|---|---|
| **Committed** | Being built in the first twelve weeks, as described | §2.1, §3, §6 (ABI and schedules), §8, §9, §10, §11.1, §11.2 (backend A), §9.2 (the Substrait subset), §13.3 (ownership and sizing), §13.4, §14.4, §17 |
| **Planned** | Needed for M2–M3; the shape is settled, the detail will move | §4, §5 (the dialects, from M3 — see below), §7, §11.3 (aggregation), §13.3.3 (arena, from M2), Appendix A |
| **Intended** | M4–M6; direction agreed, design will change on contact | §11.2 (backends B-text and C), §11.3 (joins, sort), §12, §13, §13.2, §14.1, §15 (M4–M6) |
| **Speculative** | Recorded thinking, not a promise; may never be built | §7.5 beyond a first registry, §13.1, §14.2, §15 (M7+), decimal128, nested types, non-NVIDIA targets |

One entry deserves spelling out, because it moved. **§5's custom dialects are Planned, not
Committed.** The first twelve weeks use MLIR but write no dialect of their own: the expression tree
of §9.1 lowers through `arith`, `math` and `scf`, and existing conversions carry it to LLVM and NVVM.
`expr`, `unit`, `subop` and `rel` become worth their weight at M3, when there is structure worth
naming — and they arrive above a lowering that already exists rather than replacing one.

If you read only three things, read:

- **§4 The product decomposition** — why each layer is independently shippable.
- **§6 Execution units and the kernel ABI** — the single idea the whole system is built around.
- **§15 Milestones** — what exists after 6 weeks, after 4 months, after a year.

---

## 1. Goals, non-goals, and the decisions already made

### 1.1 Goals

1. Consume **Substrait** query plans.
2. Input and output data in **Apache Arrow** format.
3. Target **NVIDIA GPUs** and **x86-64 / ARM64 CPUs**.
4. Keep the JIT compiler **largely common** between GPU and CPU.
5. Be a **real engine**: joins with multiple strategies, window functions, spilling, multi-device.
6. **Full fusion**: filter + project + group-by/aggregate collapse into one kernel with no
   intermediate materialization unless a pipeline breaker demands it.
7. **Modularity**: the JIT alone must be usable as a drop-in code generator for another system
   (cuDF first), with nothing else of ours attached.
8. **Transparent CPU fallback** for query fragments a GPU cannot run well.
9. **Flat, pointer-free, Arrow-shaped intermediates** so any execution unit's output can become
   any other unit's input across address spaces without conversion.
10. **Serializable and human-readable** at every lowering stage.
11. **Be an experimentation framework**, from day one: a measurement instrument for finding where
    today's engines (cuDF first) fall short of a close-to-ideal implementation, and for quantifying
    how much of that gap generated code can actually close. Warm-up cost is explicitly not a
    constraint in this mode (§14.0, §14.4).

### 1.2 Non-goals (v1)

- Storage engine, transactions, catalog, SQL parser/binder. We start at Substrait.
- Distributed / multi-node execution. Single node, multiple GPUs.
- A cost-based optimizer (see §1.3).
- Non-NVIDIA GPUs. The target abstraction keeps the door open; nothing more.
- Decimal128 and nested types in the first 12 months (see §1.3).

### 1.3 Decisions already taken

| Decision | Choice | Consequence |
|---|---|---|
| Optimizer ownership | **Consume already-optimized Substrait.** We own physical planning: fusion, data-structure selection, placement, scheduling. A *naive normalizer* pass (correct, deliberately unsophisticated) handles raw logical plans so nothing is un-runnable. | Small surface; pluggable under DataFusion / Calcite / Velox / DuckDB planners. Normalizer is a swappable stage — it can grow into a real optimizer later without the core depending on it. |
| Null representation | **Arrow validity bitmaps only.** No inline sentinel nulls, anywhere — not in intermediates, spill buffers, accumulators, or hash-table payloads. | See §8. This is a hard constraint, and it turns out to be a *performance advantage* on GPU, not just a compatibility one. |
| Type scope, first 12 months | Fixed-width numerics, bool, date/time, dictionary codes, and strings. Dictionary comparison and fixed-width-output string predicates land in the first twelve weeks; string *production* is M2 (§15.1.3). | Decimal128 and nested (list/struct/map) are designed-for but deferred. |
| Language / deps | **C++20, vendored + pinned LLVM/MLIR.** | Matches cuDF, Velox, HeavyDB, MLIR itself. Lets us extract Apache-2.0 code from HeavyDB and link directly into cuDF/Velox with no FFI. Cost: a heavy pinned dependency and exposure to MLIR API churn (§16). |
| Integration posture | **Comparability first, production later.** Integrations are built early and taken seriously, but as *instruments* — run the same work through both engines on the same buffers and measure — not as production drop-ins. Production-readiness is a later, deliberate phase. | Shapes what the cuDF adapter is (a bench harness, §14.4) and frees us to trade warm-up cost for code quality while we are measuring ceilings. |
| Resourcing assumption | 1–2 engineers, 12–18 months. | Milestones are sequenced single-track with one integration beachhead at a time. The schedule depends on aggressive reuse from permissively-licensed systems; §2.1 is the inventory, including which parts are genuinely cheap to take and which only look it. |

### 1.4 The quality bar: what we defer, and what we never defer

This project has two jobs that could pull against each other: **harvest performance insight early**,
and **eventually be an exceptionally good production system**. *Eventually* is load-bearing — that is
the destination, not an early milestone, and early milestones are expected to look unfinished.

The two are compatible, but only if we are explicit about which properties can be added later and
which cannot. Most of the ways a system like this ends up permanently mediocre are decisions taken —
or skipped — in the first three months, and they are a small, identifiable set.

**The governing rule: one codebase, no throwaway prototype.** The experiment harness (§14.4) is
production infrastructure that happens to pay off early. The oracle kernels become permanent
performance-regression targets. The variant racer becomes the offline autotuner that fits the
planner's heuristics. The differential tester becomes correctness CI. The instrumentation becomes
EXPLAIN ANALYZE. Nothing in §14.4 is scaffolding to be discarded, which is precisely why early
experimentation costs the production timeline nothing.

**Deferred deliberately** — genuinely cheap to add later, no rework implied:

- API stability guarantees and semantic versioning of the public surface.
- Upstream integration hardening: packaging, build integration, review cycles.
- Breadth: decimal128, nested types, the long tail of scalar functions, non-NVIDIA targets.
- Peak-performance polish: DogQC-style lane refill, a Flying-Start-class baseline backend,
  cross-query compilation reuse.

**Never deferred** — expensive or impossible to retrofit, therefore designed in from M0:

| Property | Why it cannot wait |
|---|---|
| **Declarative null semantics** (§8.2) | Null handling smeared across per-operator code is the single most common source of silent wrong answers in engines of this kind, and centralizing it later means rewriting every operator. |
| **Differential testing on both targets** (§17) | CPU/GPU divergence found late costs unbounded time to localize, because by then the suspect surface is the whole compiler. From M1 every test runs on both. |
| **Exhaustive compilation cache keys** (§11.2) | A wrong cache hit is a *silent wrong answer* served at full speed — the worst failure mode this system has. The key must cover IR, target, arch, runtime-library version, and every specialization flag (including `null_count == 0`) from the first cache write, and be version-stamped so a stale entry cannot be misread. |
| **Versioned on-disk and cross-device formats** | Flat buffers, MLIR bytecode, and cached cubins all cross process and version boundaries. An unversioned format becomes either permanent compatibility debt or silent corruption; a four-byte version stamp costs nothing now. |
| **Errors as values, never UB** (§12.4) | Generated kernels cannot throw, and a GPU kernel that reads out of bounds corrupts quietly. Every failure mode is an enumerated `meld_status` code from day one: overflow, OOM, arena exhaustion, watchdog. No silent truncation, no unchecked arithmetic on a fast path. |
| **The flat-buffer / no-pointer invariant** (§3) | Violating it once, anywhere, forfeits the fallback and device-placement story for the whole system. It is only an invariant if it is never bent. |
| **Determinism policy** (§18.3) | Whether floating-point aggregation is reproducible is an API promise. Making it later is a breaking change; deciding it before M3 is free. |
| **Observability at every stage** (§17) | Retrofitting instrumentation into generated code is invasive. Metrics attach to plan nodes from the start. |

**The list above is deliberately short, and that is the point.** Everything not on it should be built
roughly and improved later: narrow type coverage, naive data structures, unoptimized kernels, ugly
internals, missing operators, unhelpful error messages, no packaging, hand-built plans instead of a
planner. Early milestones *should* look unfinished, and a 1–2 person team that polishes early will
not reach M5.

What the never-defer list protects against is a different thing from lack of polish: decisions that
foreclose futures, and mechanisms that produce silent wrongness. A missing optimization is visible
and fixable at any time. A cache that occasionally serves the wrong kernel, a null convention smeared
across fifty operators, or an unversioned format already written to disk are none of those things.

So the reading of §14.0 is: *integration* is staged, and production integration comes later.
**Foundations are not staged, but polish is** — and the experimentation phase is early harvest from
artifacts that sit on the production path anyway.

---

## 2. Prior art, and what we take from each

We are not inventing a query compiler from scratch. Almost every mechanism below has a known-good
precedent; the contribution is the *composition* and the *modularity*.

| Source | What we take | What we reject or change |
|---|---|---|
| **HeavyDB** (Apache-2.0) | The `query_func` / `row_func` split; the **(start, stride) unification** — GPU passes `(globalThreadIdx, gridStride)`, CPU passes `(0, 1)`; the **runtime-library-as-bitcode** trick (write runtime in C++, compile to LLVM bitcode, link into the JIT module, inline); perfect-hash group-by for dense key ranges; per-fragment kernel dispatch; CPU retry on GPU failure. Code can be extracted directly. | **Inline sentinel nulls** (`NULL_INT`, `NULL_DOUBLE`, …) — replaced wholesale by validity bitmaps. Also: Calcite coupling, row-wise `ResultSet` layouts, the monolithic `Executor` god-object, and the absence of a stable IR between stages. |
| **HyPer** (Neumann 2011) | Data-centric compilation; the produce/consume model; pipeline breakers as the natural fusion boundary. | Nothing structural; we express the same thing declaratively in MLIR rather than via C++ template recursion. |
| **Umbra** — *Tidy Tuples and Flying Start* | **Adaptive execution**: start executing immediately with a fast-but-dumb path, switch to optimized machine code mid-query when it is ready. A custom IR layer above LLVM to keep compile latency down. | We get tier-0 for free by falling back to library primitives (cuDF / a small vectorized CPU kernel set) rather than writing our own baseline compiler. A Flying-Start-style backend is a post-v1 option, not v1. |
| **LingoDB** (VLDB 2022/2023) | The **layered MLIR dialect stack** for relational algebra, and the *sub-operator* idea: a physical layer of small, composable, data-structure-centric operators below relational algebra and above imperative code. Proof that <2 kLoC of optimization code suffices when MLIR carries the infrastructure. | We add explicit device placement and a distinct *execution-unit* layer between sub-operators and imperative code, because heterogeneity and the kernel ABI are first-class for us. |
| **Proteus / HetExchange** (VLDB 2019) | Encapsulating heterogeneous parallelism **in the plan itself**: explicit `router`, `mem-move`, `pack`/`unpack` operators, so placement is an inspectable, serializable plan property rather than scheduler folklore. | — |
| **Crystal / Shanbhag et al.** (SIGMOD 2020, 2022) | The **tile-based execution model**: a thread *block* is the unit of execution, cooperatively processing a tile of rows through registers and shared memory via block-wide primitives (BlockLoad, BlockScan, BlockReduce, block-cooperative probe). This is how you saturate GPU memory bandwidth. | — |
| **DogQC** (Funke & Teubner, VLDB 2020) | Divergence handling for non-uniform data: lane refill / push-down parallelism inside a fused pipeline. | Deferred past v1, but the tile schedule is designed so it can be added without changing the ABI. |
| **Morsel-driven parallelism** (Leis et al. 2014) and *Heterogeneous Intra-Pipeline Device-Parallel Aggregations* (TUM, DaMoN 2024; prototyped in Intel's HDK, a HeavyDB fork) | Morsels as the scheduling quantum; per-device local aggregation followed by merge; **work stealing across device classes at the tail** to kill stragglers. Reported lesson: local aggregation cuts cross-device traffic by ~80%, and morsel size is the tuning knob that matters. | — |
| *From Custom-Fit to Portable* (Kabadzhov et al., arXiv 2607.07632, 2026; a preprint, not peer-reviewed) and the "synthesized vs engineered" line of work | The central pragmatic lesson: **JIT code generation and hand-tuned library primitives each win in different places.** A good compiler knows about the library and calls into it — sorts, large scans, radix partitioning — rather than synthesizing everything. | We reject "compile everything." §7.4 defines the fusion budget and §11 the primitive-call boundary. |
| **Sirius**, **BlazingSQL**, **Theseus** | **Sirius:** validation that GPU execution plugged under an existing engine, with CPU fallback, is a viable product shape, and that plugging under DuckDB is a practical distribution channel. It accepts Substrait by lowering it into DuckDB's logical plan, and falls back to DuckDB's CPU engine. **BlazingSQL** (abandoned since 2021) and **Theseus**: GPU SQL engines planned through Apache Calcite; neither describes a CPU fallback (Theseus does have a Velox CPU backend, beside its CUDA and ROCm ones). | — |
| **cuDF**, **Velox** | The integration beachheads (§14). cuDF's JIT transform path (NVRTC + Jitify, ~600 ms cold compile, ~3 ms cached, ~130 KB/kernel) is the concrete thing we aim to beat. | — |

### 2.1 What we extract, and what extraction actually costs

The 18-month figure is only defensible on the assumption of **aggressive, intelligent reuse from
permissively-licensed systems**. That assumption deserves to be an inventory rather than a hope, so
here is what comes from where, and — more importantly — in what *mode*.

Four modes, and the distinction matters more than the list:

| Mode | Meaning | Cost |
|---|---|---|
| **Link** | Depend on it; copy nothing | Near zero, plus a dependency |
| **Lift** | Take the code, with attribution | Low; integration and test only |
| **Adapt** | Take the structure, rewrite the specifics | Moderate — and routinely underestimated |
| **Study** | Read the design, write our own | Saves design time, not implementation time |

| Component | From | License | Mode | What has to change |
|---|---|---|---|---|
| HyperLogLog cardinality estimation (§13.3.2) | HeavyDB | Apache-2.0 | **Lift** | Self-contained sketch; essentially drops in |
| Date/time functions — truncate, extract, arithmetic | HeavyDB | Apache-2.0 | **Lift** | Tedious, well-tested, no reason to rewrite. Null handling at the edges only |
| PTX generation, CUDA module load and cache | HeavyDB | Apache-2.0 | **Lift** | Modernize to current driver APIs |
| The runtime-library-as-bitcode pattern (§10) | HeavyDB | Apache-2.0 | **Adapt** | The *structure* transfers; the code does not. Its runtime is built on sentinel nulls, which §8.2 rejects — so every function is rewritten around `(value, valid)` pairs |
| Perfect-hash versus baseline group-by selection | HeavyDB | Apache-2.0 | **Adapt** | Decision logic and key packing transfer; layout changes for occupancy bitmaps |
| One-to-many join hash table (CSR layout) | HeavyDB | Apache-2.0 | **Adapt** | Same — relayout for flat, pointer-free buffers |
| Compiler infrastructure, NVPTX backend, ORC JIT | LLVM/MLIR | Apache-2.0 + LLVM exception | **Link** | The single largest saving in the project |
| C++ emitter scaffolding (backend C, §11.2) | MLIR `EmitC` | Apache-2.0 + LLVM exception | **Adapt** | Retarget from C to CUDA C++ |
| Sort, scan, reduce, radix partition | CUB / CCCL | Apache-2.0 | **Link** | Call them; §7.5 is explicit that we do not synthesize these |
| GPU string and device primitives | cuDF | Apache-2.0 | **Link** | Integration is the point (§14.1) |
| Arrow layout, C Data Interface, bitmap utilities | Apache Arrow | Apache-2.0 | **Link / Lift** | — |
| Expression and function semantics, edge cases | Velox | Apache-2.0 | **Study** | Reference for Presto/Spark behaviour |
| SQL semantics reference and `sqllogictest` corpus | DuckDB | MIT | **Study / Lift** | The test corpus is worth as much as the code |
| Sub-operator dialect design | LingoDB | *verify before use* | **Study** | §18.2 — read it before inventing in parallel |
| Substrait protobuf definitions | Substrait | Apache-2.0 | **Link** | Generated C++ from the `.proto` files; the subset consumer of §9.2 needs nothing more. `substrait-mlir-contrib` is WIP and optional (§16) |
| ClickBench queries and data | ClickBench | Apache-2.0 | **Lift** | — |
| TPC-H / TPC-DS kits | TPC | TPC EULA | **Special** | Usable for measurement; the TPC names carry publication conditions |

#### The part that is easy to get wrong

**Extraction is not free, and "Adapt" is where schedules die.** Ported code carries the assumptions of
the system it came from, and those assumptions are invisible until they fail. The clearest case here
is the one we have already committed to: HeavyDB's runtime library is the single best template for
§10's design, and almost none of its code survives contact with §8.2, because sentinel nulls are
threaded through every function in it. We take the *idea* — one C++ source tree compiled to bitcode
for both targets, linked and inlined — and write the functions again.

So the honest accounting is: **Link and Lift make the schedule work; Adapt makes the design work.**
The first two save implementation time, which is what 18 months is short of. The third saves design
time, which is valuable but does not move the same number. A plan that counts Adapt as though it were
Lift is how an 18-month estimate becomes a 36-month one.

#### License hygiene, so this stays cheap

Everything above is Apache-2.0 or MIT, both compatible with an Apache-2.0 project, and Apache-2.0's
patent grant is a reason to prefer it. Three practices keep it that way:

- **Verify the license at extraction time**, not from this table. Projects relicense, and vendored
  subdirectories often differ from the repository root.
- **Per-file provenance headers and a `NOTICE` file.** Apache-2.0 requires attribution and a statement
  of changes; doing it at the moment of extraction costs nothing and is unpleasant to reconstruct.
- **No GPL or AGPL, at any depth.** Not a legal opinion — a scope decision, because the whole point is
  to be embeddable inside cuDF and Velox, and a copyleft dependency makes that impossible.

---

## 3. The central idea, in one page

Everything hangs off one abstraction: the **execution unit**.

An execution unit is a maximal fused strand of work: it reads from one or more *sources*
(an Arrow table chunk, or a materialized intermediate buffer), streams tuples through an arbitrary
chain of filters, projections, expression evaluation and probe-side operations **entirely in
registers**, and terminates at one or more *sinks* (a materialized buffer, a hash table, a sorted
run). Pipeline breakers delimit units. Nothing between a unit's source and sink is ever written to
memory.

A unit compiles to exactly **one function**, with one signature, for both device classes:

```c
void meld_unit(const meld_args* args,       // flat POD: buffer bases + scalar constants
               int64_t  tid_start,          // GPU: blockIdx.x*blockDim.x + threadIdx.x ; CPU: 0
               int64_t  tid_stride,         // GPU: gridDim.x*blockDim.x                ; CPU: 1
               int64_t  row_begin,          // morsel bounds
               int64_t  row_end,
               meld_status* status);        // flat error/overflow slot, set atomically
```

That single parameterization is what makes "the JIT is largely common between GPU and CPU" true
rather than aspirational:

- On **GPU**, consecutive threads take consecutive rows (`stride = grid size`), which is exactly
  what memory coalescing wants. Parallelism comes from the stride.
- On **CPU**, one worker runs `(0, 1)` over a morsel and the loop vectorizes. Parallelism comes from
  splitting the row range across morsels, not from the stride.

The same IR, the same inlined runtime functions, the same null semantics; two different launchers.

Two further invariants make the rest of the system fall out:

1. **No buffer payload ever contains a pointer.** Cross-buffer references are `(buffer_id, offset)`
   pairs resolved through `meld_args` at launch. Therefore any unit's output can be handed to any
   other unit on any device with at most a `memcpy` — and often not even that.
2. **Every unit boundary is a materialization point, and materialized buffers are Arrow.** Therefore
   falling back from GPU to CPU mid-query is a re-dispatch of remaining morsels, not a re-plan. And
   therefore our intermediates are directly consumable by cuDF, Velox, Arrow, and anything else in
   the ecosystem.

---

## 4. The product decomposition

Modularity is a delivery strategy, not an aesthetic. The system is a stack of libraries where
**every layer is useful without the layers above it**, and no layer depends upward.

```
  ┌───────────────────────────────────────────────────────────────┐
  │  adapters:   meld-cudf     meld-velox     meld-arrow (ADBC)   │
  └───────────────────────────────────────────────────────────────┘
                      │             │              │
  ┌───────────────────┴─────────────┴──────────────┴──────────────┐
  │  L4  meld-plan   Substrait -> rel -> subop.  Naive            │
  │                  normalizer, fusion, capability analysis,     │
  │                  CPU/GPU placement.                           │
  ├───────────────────────────────────────────────────────────────┤
  │  L3  meld-exec   Morsel scheduler, streams, multi-GPU,        │
  │                  buffer manager, spill, watchdog, fallback,   │
  │                  adaptive tiering.                            │
  ├───────────────────────────────────────────────────────────────┤
  │  L2  meld-ops    Sub-operator codegen templates plus          │
  │                  device-portable data structures: hash        │
  │                  tables, sorted runs, string arenas.          │
  ├───────────────────────────────────────────────────────────────┤
  │  L1  meld-jit    THE COMPILER. Builder facade (loops, not     │
  │                  SSA), `unit` dialect, lowering, CPU ORC and  │
  │                  GPU PTX backends, module cache.              │
  │                  *No query semantics whatsoever.*             │
  ├───────────────────────────────────────────────────────────────┤
  │  L0  meld-rt     Runtime support library. One C++ source      │
  │                  tree, built three ways: host native, host    │
  │                  bitcode, device LTO-IR.                      │
  └───────────────────────────────────────────────────────────────┘
```

The hard rule: **`meld-jit` must not depend on `meld-ops`, `meld-exec`, or `meld-plan`.** It
knows about loops, values, nullability, buffers and targets — not about joins. This is what lets
cuDF take L0+L1 and nothing else, which is the entire first deliverable.

| Layer | Standalone value | Who would take just this |
|---|---|---|
| L0+L1 | "Give me a fused elementwise/UDF kernel for CPU or GPU from an expression tree, fast." | cuDF (replacing the NVRTC/Jitify path), Velox expression eval, any Arrow-native tool |
| +L2 | "…and give me group-by aggregation and joins as fused units over flat buffers." | cuDF groupby, Velox HashAggregation / HashJoin |
| +L3 | "…and schedule them across my GPUs and cores." | A system that has a planner but no runtime |
| +L4 | A complete Substrait-to-execution engine. | End users, DuckDB/Presto acceleration |

---

## 5. The IR stack

We use **MLIR**. The justification is not novelty: it gives us, for free, the things this project
would otherwise spend months on — a textual *and* binary serialization at every stage, a verifier,
a pass manager, region/SSA infrastructure, pattern rewriting, location tracking for diagnostics, and
`mlir-opt`-style tooling so any stage can be dumped, edited by hand, and replayed. Requirement 10
("everything serializable and human & machine readable") is satisfied by construction.

The cost is a pinned LLVM/MLIR build and exposure to API churn. We mitigate both in §16.

### 5.1 Dialects

```
  Substrait protobuf
        │  (meld-translate)
        ▼
  ┌──────────┐   1:1 with the protobuf. Import/export only, no semantics.
  │ substrait│   Reuse substrait-mlir-contrib if it is usable; else a thin importer
  └────┬─────┘   straight to `rel` (it is WIP with no stability guarantees — see §16).
       ▼
  ┌──────────┐   Logical relational algebra. rel.read / filter / project / aggregate /
  │   rel    │   join / sort / window / set_op / limit. Expressions live in nested
  └────┬─────┘   regions using the `expr` dialect. Naive normalizer runs here.
       ▼
  ┌──────────┐   Physical sub-operators. Data structures are explicit SSA values.
  │  subop   │   subop.scan, .map, .filter, .ht_build, .ht_probe, .materialize,
  └────┬─────┘   .sort_run, .merge, plus xfer.route / xfer.move / xfer.pack.
       │         Each op carries a #meld.target<gpu|cpu> placement attribute.
       ▼         ── THIS is where fusion and placement decisions are made ──
  ┌──────────┐   Execution units. One unit.func == one kernel. Explicit loop nest
  │   unit   │   with (start, stride); explicit sources and sinks; tiles.
  └────┬─────┘   ── THIS is the public builder API's level. No SSA exposed. ──
       ▼
  scf + arith + memref/llvm  (+ nvvm / gpu for device)
       ▼
  LLVM IR ──► ORC JIT (CPU)   |   NVPTX→PTX→cubin  or  NVVM→nvJitLink (GPU)
```

`expr` is a cross-cutting dialect used inside `rel`, `subop` and `unit` regions: scalar and
aggregate expressions with **nullability in the type** (`!expr.nullable<i32>`, `!expr.str`,
`!expr.dict<i32>`). Each op declares its null behaviour through a `NullPropagation` trait
(`strict` — null in, null out; `custom` — e.g. `COALESCE`, `IS NULL`, `AND`/`OR` three-valued;
`never_null` — e.g. `COUNT`). Null handling is therefore *declarative*, generated once, and
impossible to get inconsistently wrong per-operator. This is the structural fix for the class of
bug that inline sentinel nulls invite.

### 5.2 Worked example

TPC-H Q6-shaped input (`SELECT sum(l_extendedprice*l_discount) FROM lineitem WHERE l_shipdate >= d1
AND l_shipdate < d2 AND l_discount BETWEEN a AND b AND l_quantity < q`), abbreviated at each level.

**`rel`** — straight from Substrait, one operator per relational concept:

```mlir
%0 = rel.read @lineitem : !rel.table<l_shipdate: date32, l_discount: f64?, ...>
%1 = rel.filter %0 { ^bb0(%t: !rel.tuple):
       %a = expr.ge  %t["l_shipdate"], expr.const<date32: 8766>
       %b = expr.lt  %t["l_shipdate"], expr.const<date32: 9131>
       %c = expr.between %t["l_discount"], 0.05, 0.07
       %d = expr.lt  %t["l_quantity"], expr.const<f64: 24.0>
       rel.yield expr.and(%a, %b, %c, %d) : !expr.nullable<i1>
     }
%2 = rel.aggregate %1 groups=[] aggs=[sum(expr.mul(%t["l_extendedprice"], %t["l_discount"]))]
```

**`subop`** — physical, with data structures and placement made explicit. Note that the whole query
is one pipeline: scan → filter → map → scalar-aggregate sink, no breaker in the middle.

```mlir
%acc  = subop.create_agg_state {aggs = [#sum<f64>]} : !subop.agg<f64?>   // {value, valid} pair
%strm = subop.scan @lineitem cols=[...]      {target = #meld.target<gpu>}
%f    = subop.filter %strm { ... }           {target = #meld.target<gpu>}
%m    = subop.map %f -> "rev" { ... }        {target = #meld.target<gpu>}
        subop.agg_update %acc, %m["rev"]     {target = #meld.target<gpu>, combine = #atomic}
```

**`unit`** — after fusion. One `unit.func`; the loop and the ABI are now explicit. This is the level
an embedder sees and the level a human debugs.

```mlir
unit.func @q6_unit(%args: !unit.args) attributes {schedule = #meld.tiled<items=4, block=256>} {
  %in_ship  = unit.source_column %args[0] : !unit.column<date32>
  %in_disc  = unit.source_column %args[1] : !unit.column<f64?>
  %acc      = unit.sink_agg     %args[6] : !unit.agg<f64?>
  unit.for_each_tile %row {
    %ship = unit.load %in_ship[%row]                  // -> (i32, i1 valid)
    %disc = unit.load %in_disc[%row]
    %keep = unit.and(unit.ge(%ship, %c1), unit.lt(%disc, %c2), ...)   // 3-valued
    unit.if %keep {                                   // null treated as false, per SQL
      %rev = unit.mul(%disc, unit.load(%in_ext,%row))
      unit.agg_add %acc, %rev
    }
  }
}
```

Nothing above mentions `phi`, basic blocks, address spaces, or `getelementptr`. That is the point —
see §9.

**Appendix A carries this all the way through** for a grouped aggregation (a TPC-H Q1 shape): the
Substrait input, all four dialects, the lowered NVVM and the CPU equivalent of the same unit, plus a
table of which stage decided what.

---

## 6. Execution units and the kernel ABI

### 6.1 What delimits a unit

A unit ends at a **pipeline breaker** — an operator that cannot emit an output tuple until it has
consumed all (or a partition of) its input:

| Breaker | Sink written by the upstream unit | Source read by the downstream unit |
|---|---|---|
| Hash aggregation | hash table (flat) | hash table scan |
| Hash join build | join hash table (flat, CSR) | probe reads it as a lookup structure |
| Sort | sorted runs | merge |
| Window | partitioned + sorted runs | frame evaluation |
| Device crossing | Arrow buffer in source memory space | Arrow buffer in destination memory space |
| Materialization forced by fusion budget (§7.4) | Arrow buffer | Arrow buffer |

Everything between two breakers fuses. A hash-join *probe* is **not** a breaker — it fuses into the
probing pipeline, which is what makes `scan → filter → probe → probe → aggregate` a single kernel.

### 6.2 The argument block

`meld_args` is a flat POD struct built at launch time. It is the **only** place a pointer appears:

```c
typedef struct { uint64_t base; int64_t len; int32_t kind; int32_t elem_width; } meld_buffer;

typedef struct {                // the driving source's chunks, see §6.5
  int32_t n_chunks;
  int32_t n_slots;              // buffer slots per chunk (validity/values/offsets per column)
  int64_t total_tiles;          // Σ ceil(rows[c] / tile_rows)
  // uint64_t bases[n_chunks * n_slots];   per-chunk buffer addresses
  // int64_t  rows[n_chunks];
  // int64_t  tile_prefix[n_chunks + 1];   exclusive prefix sum of per-chunk tile counts
} meld_chunk_table;

typedef struct {                // executor-owned scratch, see §13.3.3
  uint64_t base;                // device/host address
  int64_t  size;                // per-unit budget, not all free memory
  int64_t  offset;              // atomically bumped; sub-allocation returns OFFSETS
} meld_arena;

typedef struct {
  int32_t            n_buffers;
  int32_t            n_scalars;
  int64_t            deadline_ns;  // 0 = none; checked every N tiles (§13.4)
  meld_chunk_table   source;       // chunked inputs
  meld_arena         arena;        // reserved from M1, zero-sized until M2 needs it
  meld_buffer        buffers[];    // unchunked: hash tables, sinks, dictionaries
  // scalars follow, 8-byte aligned
} meld_args;
```

On GPU this struct is memcpy'd to device memory (or passed as a kernel parameter when small) and
`base` holds device pointers. On CPU `base` holds host pointers. Buffer *contents* are identical
byte-for-byte between the two — that is the relocatability invariant. A buffer that needs to
reference another buffer stores `(buffer_id, offset)`, never an address.

### 6.3 Two schedules, both targets

A unit declares a **schedule**, and every schedule is implementable on both device classes. This is
the second unification (after `(start, stride)`), and it is what lets us reach GPU-competitive
performance rather than merely correct performance:

| Schedule | GPU meaning | CPU meaning | Used for |
|---|---|---|---|
| `linear` | grid-stride loop, one row per thread per iteration | scalar loop over the morsel, `(0,1)` | Simple maps/filters; the always-correct default |
| `tiled<items, block>` | a thread **block** cooperatively owns a tile of `block × items` rows in registers/shared memory; enables block-wide primitives (coalesced load, block scan, block reduce, block-cooperative probe) | strip-mined loop over a stack-allocated tile of `items × VL` rows, which is what makes LLVM's loop vectorizer reliable | Anything needing compaction, prefix sums, reductions, sorting, or dense probing — i.e. most real pipelines |

The insight worth stating plainly: **a tile is a GPU thread block and a CPU SIMD strip.** Once tiles
are the common currency, the same generated loop body serves warp-cooperative GPU code and
auto-vectorized CPU code, and both can call into engineered primitives (CUB on GPU, a small
hand-written kernel set on CPU) at tile granularity.

### 6.4 Launchers

The launcher is *not* generated code; it is a fixed piece of `meld-exec`:

- **CPU**: a morsel worker pool. Each worker pulls a `[row_begin, row_end)` morsel (default 64 K
  rows, tuned per unit) and calls the compiled function with `(0, 1)`.
- **GPU**: **one launch covers every chunk of the driving source that is resident on that device**
  (§6.5), with an occupancy-derived grid striding over a global *tile* space and
  `(globalThreadIdx, gridStride)` within each tile. Multiple streams keep H2D copies overlapped
  with compute.

Because the function signature is identical, a unit can be *launched either way at runtime with no
recompilation of the plan* — only a different compiled artifact for the target. This is the
mechanical basis of §12's fallback.

### 6.5 Many chunks, one launch — and why that removes a reduction

Arrow tables are chunked. If each chunk gets its own kernel launch, then every **stateful sink** gets
its own instance per launch, and the engine inherits a cross-chunk merge it never needed:

| Sink | Per-chunk launches | One launch over all chunks |
|---|---|---|
| Hash aggregation | One partial hash table per chunk, then an O(cardinality × chunks) merge | **One table.** Atomic updates from every block. No merge. |
| Scalar aggregate | One accumulator per chunk, then a reduction | One accumulator |
| Join build | One partial table per chunk, then a merge or a chained probe | One table |
| Materialization | One output buffer per chunk, then a concatenation | One buffer, atomic bump-allocated |

**The merge is the real cost, not the launch overhead.** A launch costs microseconds; merging
partial hash tables at high cardinality costs time proportional to cardinality × chunk count, plus
the memory to hold every partial table at once. So this is a materialization-avoidance mechanism in
the same family as fusion (§3) — the principle is identical, applied to the sink instead of the
pipeline interior — and the launch-overhead saving is a secondary benefit.

Concatenating chunks into one buffer first is the obvious alternative and is rejected for the same
reason: it is a copy, it doubles peak memory, and it is exactly the intermediate materialization the
design exists to avoid.

**The mechanism: a chunk table and a global tile space.**

- `meld_args` carries a **chunk table** (§6.2): per-chunk buffer bases, row counts, and an exclusive
  prefix sum of per-chunk *tile* counts. The device addresses live in the args block, which §6.2
  already designates as the only place pointers appear — so the flat-buffer invariant is untouched.
- A unit's iteration space is the concatenation of its driving source's chunks, **measured in tiles
  rather than rows**. Chunk *c* contributes `ceil(rows[c] / tile_rows)` tiles.
- A thread block claims a global tile index by grid-stride, resolves it to `(chunk, tile_in_chunk)`
  with a binary search over `tile_prefix` performed **once per block** — thread 0, broadcast through
  shared memory — loads that chunk's buffer bases into registers, and processes a tile that never
  straddles a chunk boundary.

Note that the claim is **pure arithmetic**: block *b* takes tiles *b, b+G, b+2G, …* with no atomic,
no work queue and no coordination between blocks. That is a property worth protecting — any proposal
that wants blocks to claim tiles dynamically is trading it for a contended global counter on the
hottest loop in the system (§13.4.2).

Tile-aligned rather than row-aligned matters: the lookup is per block instead of per row, uniform
across the block so it costs no divergence, and the bases are loaded once. A row-indexed binary
search would also work, but it puts an O(log C) search and its divergence on every row.

**Costs and limits, honestly:**

- A partial tile at the end of each chunk. Against typical Arrow chunk sizes (64 K–1 M rows) and
  tiles of a few hundred to a few thousand rows, the waste is well under 1%. For pathologically small
  chunks the planner coalesces below a threshold — and where a genuine concatenation is cheaper than
  the waste, it does that instead, deliberately and visibly in the plan.
- Only the **driving** source is chunk-iterated. Build-side hash tables, dictionaries and other
  breaker outputs are single flat buffers by construction (§8.1), so a fused unit has exactly one
  chunk table however many inputs it probes.
- Atomic contention replaces merge cost. At low cardinality many blocks hammer few slots, which is
  what the shared-memory pre-aggregation in §11.3 exists to absorb; the flush from shared to global
  is within-launch and needs no cross-launch reduction either way.

**Where a merge remains genuinely unavoidable:** across devices, and after a spill-and-repartition.
Multi-GPU means one table per device by construction. The property this buys is the crisp one: **the
number of merges is proportional to the number of devices, not the number of chunks.**

That is a large reduction in merge count, but it relocates the remaining cost rather than removing
it — and it relocates it to where it is most expensive. Cross-device reduction at high cardinality is
routinely the single most expensive part of a grouped aggregation, and it needs a strategy per
cardinality regime rather than one mechanism. **§13.2 is that design**, and it includes the case
where the right answer is to never build partial tables at all.

**On CPU the same mechanism applies unchanged.** Workers draw morsels from the same global tile
space, so chunk boundaries stop being scheduling boundaries on either target, and per-worker partial
tables are merged once per worker rather than once per chunk.

**Chaining across units is a different problem** with a different answer. Within a unit the chunk
table gives one launch; *between* units the DAG of kernel launches is amortized with **CUDA Graphs**,
capturing the unit DAG once per plan shape and replaying it. A grid-wide barrier via cooperative
launch would allow fusing across a breaker into a literal single kernel, but it caps occupancy by
requiring all blocks resident, and it is rarely the right trade — noted as an option, not a plan.

---

## 7. Fusion

### 7.1 The fusion pass

`subop → unit` is a single pass that walks the sub-operator graph, groups maximal breaker-free
regions into `unit.func`s, and rewrites the graph into a DAG of units connected by buffer handles.
It is target-aware: two adjacent sub-operators with different `#meld.target` attributes cannot
fuse, and the pass inserts an `xfer.move` between them.

### 7.2 What fuses

`scan → filter → map → probe → probe → map → agg_update` is one unit. Concretely, for a TPC-H Q3/Q5
shape, we expect the probing pipeline to be a single kernel that touches `lineitem` exactly once.

### 7.3 What does not fuse, and why that is fine

Build sides, sorts, and window partitioning are breakers by nature. The flat-buffer invariant means
the materialization they force is an Arrow buffer that the next unit consumes with zero conversion —
so the cost is the memory traffic, not a format tax.

### 7.4 The fusion budget

Unbounded fusion is a trap, especially on GPU: every fused operator adds live values, register
pressure rises, occupancy collapses, and the kernel spills to local memory. The fusion pass
therefore carries an explicit **budget** and will *break a unit deliberately* when it is exceeded:

- estimated live values at the widest point (proxy for register pressure),
- number of distinct source columns (proxy for load-slot pressure),
- presence of more than *N* probe operations,
- estimated instruction count.

After compilation we read back the actual register count / spill bytes from the cubin and feed it
into the cache entry. If a unit spilled badly, the next compilation of the same unit shape uses a
tighter budget. This is a small, cheap feedback loop, and it is the honest answer to "compile
everything" maximalism: sometimes two kernels beat one.

### 7.5 Knowing when to call a library instead

Following the *synthesized vs engineered* lesson: the compiler holds a registry of engineered
primitives (CUB radix sort, CUB segmented reduce, cuDF kernels, our own tuned CPU kernels) with cost
estimates. Where a sub-operator maps cleanly onto one and fusion would not have saved a pass over
memory anyway — large sorts above all — we emit a call rather than synthesize a loop. `subop`
lowering consults the registry; the decision is recorded as an attribute so it shows up in EXPLAIN.

---

## 8. Data representation, and nulls

### 8.1 Buffers

All materialized data is Arrow-layout: a validity bitmap (LSB-first, 1 = valid), a values buffer,
and for variable-width types an offsets buffer plus a data buffer. Intermediates are Arrow
`RecordBatch`-compatible, so handing one to cuDF, Velox, Arrow, or back to the caller is free.

The three invariants:

1. **Pointer-free payloads.** Cross-buffer references are `(buffer_id, offset)`.
2. **Self-describing headers** on non-Arrow structures (hash tables, sorted runs) so a receiving
   device can validate before use.
3. **Alignment** to 64 bytes so GPU and AVX-512 loads are aligned and bitmap words never straddle.

### 8.2 Nulls: validity bitmaps, no sentinels

This is a hard constraint. Sentinel nulls collide with legitimate data values, silently corrupt
aggregates and comparisons, force per-type special cases through the whole compiler, and break
zero-copy interop with every system in the Arrow ecosystem.

**In the compiler**, a nullable value is a *pair*: `(T value, i1 valid)`. Two SSA values, not one
tagged scalar. `expr` ops propagate validity according to their `NullPropagation` trait, so the
three-valued logic is written once:

```
strict:      valid_out = valid_a & valid_b                 (arithmetic, comparisons)
and:         v = a&b ; valid = (a&b unknown ? ...) — full Kleene table, generated once
never_null:  valid_out = true                              (COUNT, IS NULL, IS NOT NULL)
custom:      per-op rule                                   (COALESCE, NULLIF, CASE)
```

**In memory**, validity is a bitmap. The two meet at load/store:
`unit.load` emits a bit extract; `unit.store` emits a bit deposit.

**Bitmaps are faster than sentinels on GPU, not merely more compatible.** A 32-bit validity word is
exactly one warp's worth of lanes. So:

- Loading validity for a warp is one coalesced 32-bit load, then a shift — instead of 32 comparisons
  against a sentinel.
- Writing validity for a warp is `__ballot_sync(mask, valid)` followed by a *single* `st.global.u32`
  from one lane. Sentinel schemes have no equivalent; they pay a full-width store per value.
- Null-count fast paths become a `__popc` reduction.
- Whole-tile shortcuts are cheap: if the validity word is `0xFFFFFFFF`, the warp takes a no-null
  path with the validity computation entirely elided.

On CPU the same holds with `movemask` / `kmov` on x86 and the predicate registers on ARM SVE.

**Runtime specialization on nullability.** `null_count == 0` on an input column is part of the
compilation cache key. When a column is known non-null at launch time, the `valid` SSA chain folds
away entirely and the kernel is genuinely branch-free. This is a large win in practice — most
columns in most warehouses are non-null — and it is only available because nullability is a separate
tracked bit rather than baked into values.

**Where nulls get subtle, and the ruling in each case:**

| Case | Rule |
|---|---|
| `GROUP BY` on a nullable key | NULL is a legitimate group. Key layout carries an explicit per-key null bit; it participates in hashing. |
| Equi-join on a nullable key | NULL never matches. Probe side filters nulls before probing; build side does not insert them — **except** null-aware anti-join (`NOT IN`), which needs the classic "build side contained a null" flag. |
| `IS NOT DISTINCT FROM` | NULL matches NULL. Distinct join predicate variant; keys insert and probe with nulls included. |
| `SUM` of all-nulls | Result is NULL, not 0. Accumulator carries its own validity bit, set on first non-null contribution. |
| `COUNT(*)` vs `COUNT(x)` | `never_null`; the latter increments only when `valid`. |
| Hash table empty slots | A **reserved key value**, chosen so it cannot be produced by a canonicalized key encoding — see §11.3.1. This is a sentinel in the *slot* domain, not the data domain, and the distinction is real: it never enters an Arrow buffer, is never compared against user data as a value, and is compacted away at scan-out. |
| Spill / re-read | Bitmaps spill with their buffers; no re-encoding. |

### 8.3 Strings and dictionaries

Arrow `varchar` (32-bit offsets) and `large_varchar` (64-bit) directly. For unit outputs, strings are
written to a flat **string arena** — a values buffer plus offsets, i.e. exactly Arrow — either sized
by a counting pass or carved from an executor-supplied arena with a block-scan and one atomic per
tile (§13.3.4).

Dictionary-encoded columns stay dictionary-encoded through the pipeline wherever possible:
`!expr.dict<i32>` carries the dictionary as a side buffer, equality becomes integer equality, and
group-by keys become dense small integers, which in turn unlocks perfect hashing (§11.1). This is one
of the largest available GPU wins on real workloads and is why strings are in the first-12-months
scope rather than deferred.

---

## 9. The builder API: loops, not SSA

Embedders — cuDF above all — must not be forced to learn MLIR. `meld-jit` exposes a C++ builder
whose vocabulary is loops, values, columns and conditionals. Nullability is implicit in the value
type and propagates automatically.

```cpp
meld::UnitBuilder b("filter_project");
auto qty   = b.input_column ("l_quantity",  Type::f64().nullable());
auto disc  = b.input_column ("l_discount",  Type::f64().nullable());
auto out   = b.output_column("revenue",     Type::f64().nullable());

b.for_each_row([&](Row& r) {
    auto q = r.load(qty);                       // Value carries its validity
    r.if_(r.lt(q, r.constant(24.0)), [&] {      // NULL predicate -> not taken (SQL)
        r.store(out, r.mul(q, r.load(disc)));   // validity propagated for free
    });
});

auto unit = b.build();                                   // -> `unit` dialect module
auto gpu  = meld::compile(unit, Target::cuda(sm_90));    // cached
auto cpu  = meld::compile(unit, Target::host());         // same IR, other backend
```

Also available: `for_each_tile` (tile schedule, exposing block-wide reduce/scan/compact as method
calls), `while_`, `break_`, early `return_`, and `call_runtime("meld_str_find", ...)` to reach
`meld-rt`. A stable **C ABI** mirrors this for non-C++ embedders, and the `unit` dialect text form
is a supported input for anyone who does want to write IR by hand.

What is deliberately absent: basic blocks, `phi` nodes, address spaces, `getelementptr`, type
mangling, and any LLVM header in the public interface.

### 9.1 The expression tree — the front door

The builder above is *imperative*: loops, conditionals, explicit stores. Most callers do not want
that, they want to hand over an expression. So the front door is a **declarative expression tree**,
deliberately shaped like cuDF's AST, which makes `meld-cudf` a node-for-node translation rather than
a mapping exercise and puts the API in a form its first audience already knows.

```cpp
expr::Tree t;                                  // arena — owns every node
auto qty  = t.column("l_quantity");            // type and nullability from the schema
auto disc = t.column("l_discount");
auto keep = qty < t.lit(24.0) && disc.between(t.lit(0.05), t.lit(0.07));
auto rev  = t.select(keep, qty * (t.lit(1.0) - disc), t.null<double>());
auto k    = compile(lower(t, rev), Target::cuda(sm_90));
```

Three deliberate departures from cuDF's AST, each cheap now and expensive to retrofit:

- **The tree owns its nodes.** cuDF's original AST required callers to keep every subexpression alive
  for as long as the expression lived; `cudf::ast::tree` was added later to fix it. Start with the
  arena — a lesson to lift, not code (§2.1).
- **Nullability is derived, not assumed.** Each node computes output type *and* nullability from its
  inputs and its `NullPropagation` trait, so `t.type_of(rev)` answers `f64?` or `f64`. §8.2 depends on
  this, and it is what makes the `null_count == 0` cache specialization possible.
- **Operations resolve through a registry, not a closed enum.** cuDF uses a fixed `ast_operator`.
  Ours resolves a name against a function registry carrying signatures and null behaviour. This costs
  nothing now, gives extension functions a home, and is the single decision that determines whether
  the Substrait front door at M4 is a translation layer or a redesign — Substrait's scalar model is
  function anchors plus arguments plus literals plus field references, which a closed enum cannot
  represent. Shaping the tree to that model is the entire price of keeping M4 cheap.

Expression trees lower onto the imperative builder; it is not a parallel path. The imperative form
remains for what an expression cannot state — explicit loops, early exit, control flow beyond
`select` — which is most of what M3 and later need.

### 9.2 The Substrait subset — the other front door, from week 3

A filter and a projection over a read is a three-relation Substrait plan — `ReadRel → FilterRel →
ProjectRel` — whose condition and projections are scalar expressions of exactly the shape §9.1
models. TPC-H Q6 without its aggregate is that plan. So Substrait is not a milestone-4 deliverable;
**the subset is the primary way the compiler is driven, from week 3**, and M4 extends the *relation*
coverage rather than building the door.

Consuming that subset is cheap in a way consuming Substrait generally is not: no planner, no
placement, nothing to lower. Roughly two days — protobuf into the build, a three-relation walk,
expression translation (`FieldReference` resolved against the read schema, the `Literal` oneof for
supported types, `ScalarFunction` via anchor → `extensions` → compound name, `IfThen`, `Cast`), and
type mapping with nullability. **Extension YAML resolution is deliberately skipped**: parse the
compound name, look it up in the registry, do not fetch or validate the URI. That is the rabbit hole
and nothing about driving the compiler needs it.

Three consequences for §9.1's design, each free now and a refactor later:

- **The registry keys on name *and* argument types**, because Substrait names are compound
  (`lt:fp64_fp64`) and a registry keyed on bare name cannot resolve them.
- **`NullPropagation` uses Substrait's three shapes** — `MIRROR` (our `strict`), `DECLARED_OUTPUT`,
  `DISCRETE` — so the mapping is mechanical rather than case-by-case.
- **Field references resolve positionally as well as by name**, since Substrait addresses struct
  fields by index.

Anything outside the supported set fails with the relation or function named, never silently
mis-lowered; the accepted subset is documented and tested, and grows when something needs it.

Two things this buys immediately. Test corpora become **checked-in plan files** rather than
compiled-in C++, which removes the need for a bespoke textual format entirely — Substrait JSON is the
format. And the compiler becomes developable and testable **with neither cuDF nor a GPU present**,
which is what makes §4's independence a working property rather than a claim.

Note the interaction with §5: at this stage there is no `substrait` dialect and no `rel` dialect,
because there are no custom dialects yet. The consumer walks protobuf and calls the builder directly.
The dialect stack of §5.1 appears at M3, and the `substrait` → `rel` path in it describes M4's wider
relation coverage, not this subset.

Note that both facades are the *embedder's* interface, distinct from the internal `Emitter` waist in
§11.2 that backends implement. Neither is a general LLVM IR builder abstraction, and the system does
not contain one: SSA appears only on the pass-through path, where real LLVM constructs it for us.

---

## 10. The runtime library, and why GPU/CPU codegen stays common

`meld-rt` is one C++ source tree compiled **three ways** from identical sources:

1. **Host native** `.so` — for direct calls, the tier-0 interpreter path, and unit tests.
2. **Host LLVM bitcode** (`clang -emit-llvm -c`) — linked into every CPU JIT module, then inlined.
3. **Device IR** (`clang --cuda-device-only -emit-llvm`, or `nvcc -dlto` for LTO-IR) — linked into
   every GPU module.

Generated code calls `meld_ht_insert`, `meld_str_compare`, `meld_hash64` identically on both
targets; the linked-in implementation differs, and after linking everything hot is `always_inline`d
so there is no call overhead. Target divergence lives in `meld-rt/host/` and `meld-rt/device/`
behind `if constexpr (meld::is_device)` and overloads — atomics, warp intrinsics, ballot, shuffle,
memory fences.

This is the mechanism that makes requirement 4 real. **The code generator emits the same IR for both
targets**; the difference is which bitcode gets linked and which `(start, stride)` the launcher
passes. HeavyDB proved this works at scale; we are adopting it wholesale, minus the sentinel nulls.

A hard testing rule follows: every `meld-rt` function has a host test and a device test asserting
*identical* results, including null behaviour. Divergence between CPU and GPU results is the single
most expensive class of bug in a system like this, and it is only cheap to prevent early.

### 10.1 Where it has actually got to

`meld-rt` exists, as `lib/Runtime`, and holds the two tables. In the group table a row's keys arrive
as one word each, and the probe, the slot claim and the compacting scan-out are all there, in plain
C++ that can be read and stepped through. The join table takes the same keys the same way — one
hash, in one header, because the two ends of a table have to agree and only one of them is in a
unit — and answers with where a bucket starts and how long it is. It is compiled **two** ways, from
the one source:

1. **Host native** object code, linked into the binary, with the JIT told the addresses outright
   rather than left to find them by name in the process.
2. **Relocatable device PTX** (`nvcc -rdc=true -ptx`), carried into the binary as a string and linked
   against a compiled plan by the driver's own linker (`cuLinkAddData`) at load time, which is the
   first moment the card it will run on is known.

The second is the device half §11.1 wanted, reached by a route this toolchain can actually take:
there is no clang here to build LLVM bitcode with, and the driver links PTX to PTX perfectly well.
What divides on the target divides inside the source, behind `__CUDA_ARCH__`, and it is one thing:
**taking a slot**. The probe, the key comparison, the hash and the scan-out are written once, and the
join table divides on nothing at all — it is read-only by the time a unit sees it, so there is
nothing in it for a target to disagree about.

The line drawn between the two halves is what a value *means*. The runtime moves bytes between slots
of buffers whose widths it is told, and nothing it does depends on the plan. Everything that turns
on the type — canonicalising a float key so that its bits say what it means, and folding a row into
the group's running total — is arithmetic on a typed value, and the unit has that value in a
register already, so it stays in the generated code.

The **bitcode** route is still not built, and the reason is that it buys nothing here. Its whole
value is inlining, and an open-addressing probe spends its time on a random access to a table that
does not fit in cache; a call costs a few cycles against a miss costing a hundred. It was also, on
the list above, the way to the device — and it turned out not to be the only way.

A grouped aggregation now runs on both targets, and everything the two do differently follows from
one fact: **a CPU thread has its table to itself and a launch shares one.** A thread runs a chunk and
writes only that chunk's buffers, so it takes a slot by setting a bit of an occupancy bitmap and
folds a measure by reading it, folding and writing it back, with no atomic anywhere and nothing to
publish. A launch cannot: a slot is taken with the single atomic of §11.3.1 — on a 16-bit word, the
narrowest a card will compare and exchange — and a measure is folded with **one atomic on the
group's slot**. What makes that fold possible is that a new group's measures start at the aggregate's
**identity**, so folding never has to ask whether the group has seen a value first.

The compacting scan-out is the same code either way and runs on the host either way, after the unit
rather than inside it: it is one pass over the whole table that must happen exactly once per run, and
the body of a unit is not that — every lane of a kernel runs it, and a group's new slot can be one
another group has not been read out of yet. The claims a launch leaves become the bitmap the host
reads before it runs, which is the whole of what it costs to compact both kinds of table with one
function.

Keeping the library free of MLIR, LLVM and Arrow is what keeps that door open, and is a rule rather
than an accident: nothing in `meld-rt` may include them.

---

## 11. Backends and data structures

### 11.1 CPU backend

LLVM ORC v2, with a pipeline tuned for compile latency rather than peak `-O3`. Reliable
vectorization depends on things the `tiled` schedule gives us for free: constant trip counts, no
aliasing (we emit `noalias` because buffers are disjoint by construction), and no early exits inside
the tile. A Flying-Start-style fast baseline backend is a post-v1 option; the `CodeEmitter`
interface is shaped so it can slot in.

### 11.2 GPU backend

**Start with NVPTX; add an interop backend when LTO across the cuDF boundary is wanted.** Three
emitters behind one interface — one default and two complementary fallbacks — and one variant
recorded and rejected.

First, the toolchain facts, because the naming invites a wrong mental model:

- **NVRTC does not consume IR.** Its input is CUDA C++ source, full stop. `-dlto` /
  `nvrtcGetLTOIR()` makes it *emit* LTO-IR. It is a frontend, so it is not a destination for our
  generated code.
- **libNVVM** consumes NVVM IR and emits PTX, or emits LTO-IR with `-gen-lto`. It links multiple
  NVVM IR modules at the IR level, and `nvvmLazyAddModuleToProgram()` pulls in only referenced
  symbols, which enables further optimization — the natural way to attach `meld-rt`.
- **nvJitLink** consumes LTO-IR (also PTX, cubins, fatbins), runs the optimizer over the linked
  result, and produces a loadable cubin.

**A. NVPTX-in-LLVM — the default.** Our LLVM's NVPTX backend emits PTX; `cuLinkAddData` /
`cuModuleLoadDataEx` produce and load the cubin. `meld-rt`'s device half is clang-built modern LLVM
bitcode, linked at the LLVM IR level before the backend runs. Full control, fast compiles, no
IR-version constraint, and it reuses the LLVM we already ship.

**C. CUDA C++ emission — the robust interop path.** A second emitter behind the same interface walks the
`unit` dialect and prints **CUDA C++ source**, which goes to NVRTC. With `-dlto` /
`nvrtcGetLTOIR()` the output is LTO-IR, which `nvJitLink` links **alongside cuDF's or CUB's LTO-IR**
with full cross-inlining. `meld-rt`'s device half is simply `#include`d as CUDA headers — the same
arrangement cuDF/Jitify already uses.

**B. Textual NVVM IR emission — the low-divergence interop path.** libNVVM accepts NVVM IR as
**LLVM 7.0.1 bitcode or LLVM 7.0.1 text**. Emitting *text* avoids the problem that sank the bitcode
route: LLVM's `BitcodeWriter` only writes the current format and no downgrader exists, but printing
LLVM-7 syntax ourselves needs no LLVM writer at all. Then `-gen-lto` → LTO-IR → `nvJitLink`, the same
destination as C.

**B-bitcode — rejected.** Emitting LLVM 7.0.1 *bitcode* from a modern pinned LLVM means fighting the
binary encoding, attribute and metadata record drift with no supported path. Text makes the same
destination reachable for a fraction of the effort, so the bitcode variant is not worth carrying.

**Why B-text and C are complementary rather than competing.** They reach the same place by different
roads, and their risks are uncorrelated:

| | **B-text — NVVM IR source** | **C — CUDA C++ source** |
|---|---|---|
| Cost to emit from `unit` | A printer, not a builder — see below. Emit `alloca` slots with load/store and let NVVM's `mem2reg` construct SSA, so there is no phi placement and no dominance computation. MLIR's NVVM dialect already models the address spaces and `nvvm.annotations` kernel metadata; the remaining work is typed pointers and the LLVM-7 syntax subset. | A printer over structured output. C++ has lexical scoping and mutable locals, so `for`/`if` print directly from `unit`'s structured control flow and SSA never arises at all. MLIR's `EmitC` is prior art. |
| Semantic divergence from path A | **Near zero.** We emit `fmul`, `add nsw`, `select`, `icmp` directly — the same constructs path A emits, printed differently. | Real. Our intent is routed through a C++ frontend: integer promotion, UB rules, and floating-point contraction (`--fmad` defaults to **on** in NVRTC) must all be matched deliberately. |
| Compile latency | Lower — no C++ parse | NVRTC's parse cost, the ~600 ms figure |
| SASS quality | NVVM middle-end + `ptxas` | **The same.** NVRTC's frontend adds parse time, not optimization. |
| Interface stability | **Text support is documented as deprecated and "may be removed in a later version."** Bound to the LLVM 7.0.1 dialect unless the modern dialect (LLVM 22.1.0, Blackwell+) is available. | Stable, documented, and the interface cuDF/Jitify already depends on |
| Independent value | None beyond being a backend | Doubles as observability: "show me the CUDA for this unit" |

The deprecation notice is the whole of the argument against B-text, and it is not nothing — we would
be building the interop backend on an interface NVIDIA has flagged for removal. But path A does not
depend on it, and C is a standing alternative that reaches the same destination, so the exposure is
bounded: losing B-text costs compile latency and re-opens the divergence risk, not the interop story.

**The plan, therefore:** ship A. Build C first among the fallbacks, because its observability value
lands whether or not it ever becomes the interop backend and its interface cannot be withdrawn.
Add B-text when interop is wanted in earnest and measurement says the C++ frontend's latency or
semantic drift is costing us — checking first that the text reader still exists in the CUDA version
we target.


**The decisive difference between A and C is interop, not codegen quality.** Both terminate in
`ptxas`, which does register allocation and scheduling — much of what determines SASS quality — and
LLVM's NVPTX backend is actively maintained with NVIDIA contributing to it. So A is not obviously the
weaker generator. What A *cannot* do at any quality level is **cross-inline with nvcc-compiled device
code**, and that is C's entire reason to exist.

**The C++ emitter earns its keep before it is needed as a backend.** "Show me the CUDA for this
execution unit" is a first-class observability feature even while we ship PTX: the emitted source is
readable, compilable offline with `nvcc`, and profilable in Nsight with source attribution. It also
opens a lower-friction upstream option — slotting in *behind* cuDF's existing Jitify pipeline rather
than beside it, which is a much smaller ask of a maintainer than replacing their dispatch.

**The cost to watch is semantic divergence between two device backends**: the C++ we emit and the
LLVM we emit must agree exactly on null propagation, integer overflow, and floating-point contraction
(`--fmad`, in particular, is on by default in NVRTC and must be matched deliberately rather than
accidentally). The differential harness (§14.4, §17) already runs every unit on every backend and
compares values *and* validity bitmaps, so this is covered by machinery we are building anyway — but
it is the reason a third backend is not free, and why A and C are the only two we plan to carry.


#### The emitter shim

We do **not** need a general LLVM IR builder abstraction. The narrow waist is an `Emitter` interface
with one implementation per backend, and the two kinds of implementation are not comparable in cost:

- **Pass-through (CPU, and GPU path A).** Lower `unit` → MLIR LLVM dialect → real LLVM IR, then ORC
  or NVPTX. This is the native path; there is nothing to abstract and nothing to reimplement.
- **Shim (GPU paths B-text and C).** A *printer* wearing an IRBuilder-shaped surface, so the code
  generator above the waist is written once. There is no SSA machinery, no value numbering, no
  dominance analysis, no verifier of our own — libNVVM's and NVRTC's verifiers are downstream and do
  that work for us.

The shim stays cheap because of two properties we already have:

1. **`unit` carries structured control flow.** `for_each_row`, `for_each_tile`, `if_`, `while_` are
   already structured, so a C++ emitter prints them one-to-one and never confronts SSA.
2. **For the IR emitter, `alloca` plus `mem2reg` replaces SSA construction.** Emit every local as an
   `alloca` with loads and stores at each use and definition, and let NVVM's `mem2reg` promote them
   to registers. This is what Clang itself does, and it eliminates phi placement and dominance
   frontier computation — the only genuinely difficult part of writing an IR emitter. The cost is
   verbose pre-optimization IR, which NVVM discards in its first pass.

So "add a GPU backend" is a printer plus a test that its output survives the downstream verifier —
not a compiler. That is what makes carrying two interop backends (§11.2) affordable at this headcount,
and it is why the semantic-divergence risk, not the implementation cost, is the thing to watch.


**Compilation cache**, all backends: key = hash of (canonical `unit` IR, target triple, arch, runtime
library version, specialization flags including per-column `null_count==0`, fusion budget).
Two levels: in-process LRU of loaded modules, plus an on-disk cubin/object cache. We deliberately
mirror cuDF's `LIBCUDF_KERNEL_CACHE_PATH` conventions so caches can be pre-populated in production
images the same way.

### 11.3 Data structures (`meld-ops`)

All flat, all relocatable, all with validity/occupancy bitmaps rather than sentinels.

**Aggregation hash table.** Open addressing, linear probing, power-of-two capacity.
Layout: `[header][packed encoded keys][payload validity bitmaps][payload SoA]`. Keys are **packed
and contiguous** because they are the atomic target; payloads are **SoA** because they are not. No
occupancy bitmap — emptiness is a reserved key value (§11.3.1).

- *Perfect hash / direct addressing* when the key range is small and dense — from statistics, from
  dictionary cardinality, or from a cheap min/max pre-pass. This is HeavyDB's biggest single
  aggregation win and it is even better on GPU, where it removes probing divergence entirely.
- *Baseline* open-addressing otherwise, with 64-bit key hashing and multi-column key packing.
- GPU: block-cooperative probe; `atomicAdd` for numeric payloads, CAS for slot claim. Per-block
  shared-memory pre-aggregation when cardinality is low enough to fit — the single highest-leverage
  optimization for group-by on GPU. Because one launch spans every resident chunk (§6.5), the flush
  from shared to global lands in a *single* table and there is no cross-chunk merge behind it.
- CPU: per-worker partial tables, merged at the end (the TUM lesson: local aggregation first, merge
  once; cross-device chatter is what kills heterogeneous aggregation). The merge itself, at every
  level of the hierarchy, is §13.2.
- Overflow: grow-and-rehash within a device, or spill to hash partitions and recurse.
- Scan-out is a **compaction pass**, not a copy — the table is sparse and the next unit needs a dense
  Arrow array. Its cost is proportional to capacity rather than cardinality, which is half of the
  load-factor trade-off (§13.2.7).

#### 11.3.1 Empty-slot markers, and why this is not the sentinel we rejected

The table needs to distinguish an unused slot from a used one, and §8.2's first answer — an occupancy
bitmap, no reserved key — is right about the principle and wrong about the mechanism.

**The mechanism problem is concurrent insert.** Claiming a slot wants a *single* atomic that both
takes ownership and publishes the key: `atomicCAS(&keys[slot], EMPTY, mine)` succeeds only if the slot
was free, and on success the key is already visible to every other thread. Splitting that into an
`atomicOr` on a bitmap plus a separate key store opens a window where a concurrent probe sees
occupied = 1 and reads a key that has not landed yet. Closing the window needs a `__threadfence()` and
a second published bit on every insert, which is a real cost on the hottest loop in the operator.

**The principle survives because these are different sentinels:**

| | Data sentinel — rejected (§8.2) | Slot marker — used |
|---|---|---|
| Lives in | an Arrow column, alongside real values | a hash-table slot; never in any buffer passed onward |
| Collides with | legitimate data values, by construction | nothing, when chosen against a canonicalized key encoding |
| Escapes? | Yes — corrupts aggregates, comparisons, and interop silently | No — compacted away at scan-out (§13.2.7) |

**Choosing one that cannot collide** depends on the key shape, and only one case is awkward:

| Key | `EMPTY` |
|---|---|
| **Nullable, narrower than the slot** (32-bit and narrower, dates, dictionary codes) | Free. The slot holds an *encoded* key in a wider word, so there are spare bit patterns for both `NULL` and `EMPTY`. |
| **Non-nullable, narrower than the slot** (an `i32` key in an `i64` slot) | Any bit pattern outside the source range. |
| **Full-range 64-bit** | No spare patterns, and nullable is worse — 65 bits in a 64-bit word. Pad to two words and use the protocol below. |
| **Multi-column, any width** | The common case for real `GROUP BY`, not an exotic one: three `i64` columns is 192 bits. Pack contiguously and use the protocol below. |

**A slot does not hold `(value, is_null)` side by side, and it matters.** Interleaving them —
`struct { int64_t value; int8_t is_null; }` — pads to 16 bytes for 9 bytes of content, wasting 44% of
the key array's bandwidth, and it strides every key read so a warp scanning a probe sequence loses
coalescing. Never do that.

Instead the slot holds **one encoded key**, with null-ness *in* the encoding rather than beside it:
`NULL` is a reserved bit pattern, `EMPTY` is another, and both are chosen to be unreachable by the
encoding of any real value. That is what makes a single `atomicCAS` on the key array both legal and
fast, and it is why the key array — not a bitmap, not a struct — is the thing slots are claimed in.

**Keys pack; payloads do not.** The key array is the CAS target, so a multi-column key is packed
contiguously (`keys[slot * width + i]`, width a multiple of 8) rather than split into one array per
key column — a claim has to be a single atomic on a single word, and SoA keys would put the claim and
the rest of the key in different places, reintroducing exactly the publish window the reserved value
exists to close. Payloads are under no such constraint, so they stay **SoA**, one dense array per
aggregate, which is what coalesced accumulate wants. Validity for payloads stays in bitmaps, as
everywhere else (§8.2) — payload validity is never a CAS target.

**Claiming a multi-word slot: lock the first word.** We cannot assume group keys fit in 64 bits —
`GROUP BY a, b, c` over three `i64` columns is 192, and composite keys are the norm rather than the
exception — so the general mechanism has to handle arbitrarily many components. It does, and it costs
one reserved pattern rather than a wider atomic:

```
  old = atomicCAS(&w0[slot], EMPTY, LOCKED);
  if (old == EMPTY) {                 // we own it
      write w1..wN-1;
      __threadfence();                // publish the rest before the key becomes visible
      atomicExch(&w0[slot], key0);    // release: slot is now readable
  } else if (old == LOCKED) {
      spin with __nanosleep backoff until w0 != LOCKED, then re-read
  } else if (old == key0) {
      compare w1..wN-1;               // word 0 matching is necessary, not sufficient
  }                                   // otherwise: different key, probe on
```

Three properties make this cheap rather than frightening:

- **The critical section is bounded and tiny** — a few stores, no allocation, no failure path — so a
  holder always completes. And contention needs two threads on the *same slot* at the same instant,
  which a correctly sized table makes rare.
- **It requires Volta or newer**, and that is not a detail. Pre-Volta SIMT executes a warp in
  lockstep, so a lane spinning on a lock held by another lane *of the same warp* deadlocks the warp.
  Independent thread scheduling (sm_70+) is what makes this safe, and it should be asserted at
  compile time rather than assumed.
- **Preemption cannot strand a lock**, because §13.4.2 abandons the whole launch and discards its
  output rather than resuming. A held lock dies with the table that contained it. Had we kept the
  resumable preemption that section rejected, a lock held across a preemption would poison the table
  permanently — the two decisions are load-bearing for each other.

Lock-free specializations remain worthwhile where they apply, and the generated code picks by key
width: **one word** — plain `atomicCAS`, no lock state, no spin; **two words on sm_90+** — a 128-bit
CAS (`atom.cas.b128`, PTX ISA 8.3; confirm the architecture floor before relying on it); **anything
else** — the protocol above. Indirecting through a key arena stays available for variable-length keys,
where the key does not have a fixed width at all, but it is no longer the answer for wide fixed keys:
it costs a dependent load on every probe comparison and the lock does not.

**Where it has got to.** Both halves are built, and the split fell where the *concurrency* is rather
than where the target is. A CPU chunk has its table to itself — one thread fills it, and nothing
reads it until that thread is done — so there §8.2's occupancy bitmap is right about the mechanism as
well as the principle: a bit tested and set, no atomic anywhere near it. A launch shares one table
and uses the protocol above, but on a **word beside the keys** rather than on the first key word:
that buys the single atomic which both takes the slot and says so, without having to find a bit
pattern no key can reach for keys of any width or number. The word is 16 bits, the narrowest
`atom.cas` a card offers. Reserved-value specializations stay worth having where the key shape allows
one; the claim word is what makes the general case work meanwhile. Scan-out is compacted on the host
for both kinds of table, by one function — §13.2.7's block-wide scan is what replaces that when a
table stops being copied back at all.

**No tombstones.** Aggregation and join-build tables are insert-only — nothing is ever deleted — so
there is no `DELETED` state, no tombstone poisoning, and no compaction-on-delete. That removes the
other classic reserved value before it can become a problem.

**Join hash table.** Build side produces a CSR-shaped structure — bucket offsets plus a row-id array
— which is flat, pointer-free, and naturally one-to-many. Strategies, selected by the planner:

| Strategy | When |
|---|---|
| Perfect hash (direct address) | dense integer / dictionary keys, small range |
| Open-addressing baseline | general equi-join |
| Partitioned radix | build side too large for cache / shared memory |
| Broadcast vs hash-partitioned | multi-GPU: small build → replicate; large build → partition and exchange over NVLink/P2P |

Build tables are also **cacheable across queries** — the same dimension side is rebuilt on every
query of a star schema. §13.6 covers the key, the invalidation problem, and why the host/device
decision is cheap for us.
| Sort-merge | inputs already sorted, or merge cheaper than build |
| Nested loop (tiled) | non-equi predicates |

**Where it has got to.** The CSR table is built, and what it turned out to be is narrower than a
strategy: nothing in the plan says *join*, so nothing had to be selected. A filter above a pairing is
read for the equalities it insists on — `and`-conjuncts only, since an `or` arm need not hold — and
the rows of the table named on one side go into buckets by those columns. The pairing's loops over
that side become one loop over a bucket, and the filter is emitted underneath exactly as written, so
it still tests every pair the table hands up. That one-sidedness is the whole of the correctness
argument: a bucket has only to be a **superset** of the rows that could match, which makes a
collision a pair tested and decided rather than a bug, lets a NULL key simply be left out, and makes
reading only part of a condition a question of speed. Float keys are declined rather than handled —
`-0.0` and `0.0` are one value with two spellings and a NaN matches nothing — and such a join falls
back to the pairing it already was.

Where the table is built fell out of §6.5 rather than being decided: only the *first* input a root
reads is fragmented between calls, so one table over the build side serves every call, and building
it on the host once a run means that on a GPU it crosses the bus once a launch instead of being
built there. A row is found again by a packed `(fragment << 32) | row`, the fragment counted from
the build input's own first, so the table says nothing about which share of the probe side a call
was given. That also requires the build side to be a scan: a row id names a row only where the row
sits in a fragment, so a computed relation is declined the same way a float key is. It is also what
lets the answer be *sized* — §13.3's estimate gives an input reached by key its fullest bucket
instead of its whole length, where a pairing would have had to make room for the product.

**Sorted runs.** GPU segmented radix sort via CUB (call the library, §7.5); CPU morsel-parallel merge
sort. Shared by ORDER BY, top-*k*, window partitioning, merge join, and sort-based aggregation
fallback when a hash table will not fit.

---

## 12. Placement, capability, and transparent CPU fallback

### 12.1 Capability model

Every `subop` operation implements a `TargetCapability` interface:

```cpp
struct Capability {
  bool     supported;       // can this op, with this configuration, run here at all?
  double   cost;            // estimated cost on this target
  Reason   why_not;         // structured, surfaced in EXPLAIN
};
Capability capabilityOn(Target, const OpConfig&) const;
```

`supported == false` examples in v1: RANGE window frames with non-trivial peer groups, regex beyond
a compiled subset, recursive CTEs, decimal128 arithmetic, some string functions, anything whose
working set provably exceeds device memory even after spilling.

### 12.2 Placement is in the plan

Placement is decided at plan time and **written into the serialized plan** as `#meld.target`
attributes, with explicit transfer operators between differently-placed regions (the HetExchange
idea):

- `xfer.route` — split or merge morsel streams across device classes (this is where a pipeline gets
  *split* between CPU and GPU rather than assigned wholesale).
- `xfer.move` — asynchronous H2D / D2H / peer-to-peer copy.
- `xfer.pack` / `xfer.unpack` — batch tuples so transfers are large enough to be worth making.

Because placement is a plan property rather than scheduler state, it is inspectable, diffable,
reproducible, and pin-able by hand for debugging or benchmarking.

### 12.3 Static fallback

Any sub-operator whose GPU capability is `unsupported` — or whose GPU cost exceeds CPU cost plus
transfer — is pinned to CPU during placement. The fusion pass then naturally produces separate units
either side of the boundary, with an `xfer.move` between them. A query with an unsupported window
function runs its scans, filters, joins and aggregations on GPU and only the window on CPU.

### 12.4 Dynamic fallback

Static analysis will not catch everything. Every kernel writes to a `meld_status` slot:

```c
typedef enum { OK=0, OOM, HT_OVERFLOW, ARENA_OVERFLOW, NUMERIC_OVERFLOW,
               UNSUPPORTED_AT_RUNTIME, WATCHDOG } meld_code;
```

On a non-OK status the scheduler consults a per-code policy: retry with a larger hash table or
arena, re-partition and recurse, or **re-dispatch this unit's remaining morsels on CPU**. Already
completed morsels keep their results.

This is cheap *only because of the invariants in §3*: unit boundaries are materialization points,
buffers are flat and Arrow-shaped, and the CPU artifact for the unit has the same signature as the
GPU one. So fallback is `memcpy` + relaunch — not a re-plan, not a re-compile (the CPU artifact is
compiled speculatively in the background for any unit we think might fall back), and not a format
conversion. **This is the payoff of the flat-buffer rule, and it is worth protecting that rule
even when a pointer would be locally convenient.**

A per-unit watchdog (time and memory budget) provides the backstop, as in HeavyDB; §13.4 is its
mechanism. It abandons the morsel rather than resuming it — morsels are sized so that discarding one
is cheap.

---

## 13. Scheduling and parallelism

- **Morsel-driven**, with a single logical work queue per unit and device-affinity hints. GPU workers
  pull large morsels (1–8 M rows, typically several Arrow chunks); CPU workers pull small ones
  (~64 K rows). Morsel size is the tuning knob that matters most — too small and scheduling
  dominates, too large and the tail straggles — so it is measured and adjusted rather than fixed
  (§13.4).
- **Cross-class work stealing at the tail.** When GPUs drain their morsels, idle CPU workers pick up
  remaining GPU morsels and vice versa. This is the specific mechanism that makes heterogeneous
  execution beat "whichever device is faster" rather than merely matching it.
- **Multi-GPU.** Per-device stream pools; input chunks assigned by device affinity (respecting where
  data already lives); build-side structures replicated when small, hash-partitioned and exchanged
  over NVLink/P2P when large. Cross-device aggregate reduction is its own problem — see §13.2.
- **Overlap.** Multiple streams per device with double-buffered morsels so H2D transfer of morsel
  *n+1* overlaps compute on morsel *n*. `xfer.move` is always asynchronous.
- **Launch amortization.** Within a unit, one launch spans every resident chunk (§6.5). Across the
  unit DAG, capture it as a **CUDA Graph** once per plan shape and replay it, so launch cost scales
  with plan shape rather than with data size.
- **Memory.** A device buffer pool with a size-class allocator (RMM-compatible so we can share cuDF's
  pool rather than fight it), plus a spill manager that pushes cold intermediates to host memory,
  then to disk. Ownership, sizing and the arena are §13.3.

### 13.1 Adaptive execution — and why it de-risks the project

Compilation latency is the standard objection to JIT query engines, and cuDF's own numbers make it
concrete: ~600 ms cold, ~3 ms cached. Our answer is two-tier execution, borrowed from Umbra:

- **Tier 0** starts *immediately* using engineered primitives — cuDF kernels on GPU, a small
  vectorized kernel set on CPU — while compilation proceeds on a background thread.
- **Tier 1** is the compiled unit; the scheduler swaps it in **at the next morsel boundary**.

Morsels are independent and units are the dispatch quantum, so switching mid-query is trivial —
no state migration, no checkpoint. This falls out of the architecture rather than being bolted on.

The strategic point: tier 0 means **there is always a working path**. If a compiled unit is slow,
buggy, or unsupported, the system degrades to cuDF-equivalent performance instead of failing. For a
1–2 person team shipping incrementally, that is worth as much as any performance feature.

### 13.2 Cross-device reduction of grouped aggregates

§6.5 removes the *per-chunk* merge and leaves one partial table per device. That is a large win, but
it relocates the remaining cost to where it hurts most rather than eliminating it: **at high
cardinality, reducing partial aggregation tables across devices is routinely the most expensive part
of the query**, and it is the part most often under-designed. It gets a section of its own because
the right algorithm changes with cardinality — this is not one mechanism with a tuning parameter.

#### 13.2.1 What actually drives the cost

| Factor | Effect |
|---|---|
| **Aggregation ratio N/C** (rows in, groups out) | The dominant term. High N/C means local pre-aggregation collapses the data and the tables to merge are small. N/C near 1 means each partial table approaches the size of the input, and reduction moves nearly as much data as the scan did. |
| **Device count D** | Total entries to combine is up to `D × C`. Each device tends to see most keys, so partial tables *overlap almost completely* — the pessimistic case is the normal one. |
| **Entry width** | keys + one payload per aggregate, plus validity. Wide aggregate lists multiply everything. |
| **Interconnect** | NVLink/NVSwitch is roughly an order of magnitude faster than PCIe, and that gap moves the strategy boundary, not just the constant. |
| **Skew** | Counter-intuitively, heavy hitters are the *easy* case: pre-aggregation collapses them to one entry each. Uniformly high cardinality is the hard case. |

The trap worth naming explicitly: **local pre-aggregation is not free when it does not aggregate.**
At N/C $\approx$ 1 it builds D near-input-sized hash tables and then merges them — strictly worse than never
having built them.

#### 13.2.2 The strategy space

**S0 — Repartition instead of reducing.** Hash-partition rows by group key across devices *during
the scan*, so each device owns a disjoint key range and its table is final. There is no reduction at
all. Moves `N × row_width` bytes instead of `D × C × entry_width`, and overlaps with the scan.
**This is the right answer at low N/C** and the one most often missed, because "pre-aggregate then
merge" is the reflex.

**S1 — Reduce-scatter across GPUs.** Each device takes ownership of `1/D` of the key space; all
devices scatter their entries for each range to its owner; each owner merges `D` slices locally.
Bandwidth-optimal (every entry moves at most once), and the merge work is *parallel across all D
devices* rather than serialized on one. The result stays distributed, which is usually what the next
unit wants anyway. **The default on NVLink/NVSwitch.**

**S2 — Tree reduction to one device.** `log₂(D)` pairwise merge rounds. Simple, good for small `D`,
and the natural choice when the consumer needs a single table on one device. Strictly worse than S1
at high cardinality because the final merge is serialized on one device and one memory pool.

**S3 — Reduce on CPU.** Ship partial tables to the host, merge across CPU cores, optionally move the
result back. Wins when: partial tables do not fit in device memory alongside everything else; the
consumer is a CPU-pinned operator anyway (§12.3), so the move is not an extra cost; or the final
result is host-bound. Loses on raw bandwidth — PCIe against NVLink — so it is a memory-pressure and
placement answer, not a throughput one.

**S4 — Sort-based merge.** Emit each partial table as a sorted run (a hash-table scan plus a radix
sort, both cheap) and multiway-merge with segment-wise aggregation. Streaming, no random access, no
atomics, and it merges tables that do not fit in memory. **The escape hatch when hashing stops
fitting**, on either device class.

**S5 — Push the reduction into the consumer.** Some consumers absorb duplicate keys for free.
`GROUP BY … ORDER BY … LIMIT k` needs only per-device top-*k* and then a merge of `k × D` candidates
rather than `C × D` entries. A subsequent aggregation over a coarser key can consume partials
directly. When it applies this is the cheapest option by a wide margin, so the planner should look
for it before costing S0–S4.

#### 13.2.3 Choosing, and why estimates are not enough

Cardinality estimates are unreliable, and this decision is unusually sensitive to them. So the
planner picks an initial strategy from statistics, and the runtime **measures the local table's fill
rate after the first few morsels and switches if reality disagrees** — the local table growing past a
threshold is direct evidence that N/C is low and S0 was the right call.

This is cheap for us specifically because the machinery already exists: morsels are independent,
units are the dispatch quantum, and §13.1 already swaps implementations at morsel boundaries. Switching
from "pre-aggregate locally" to "repartition by key" mid-scan means changing what the sink does for
subsequent morsels and repartitioning the partial table built so far — bounded work, no re-plan.

Rough initial policy, to be replaced by measurements from `meld-bench` (§14.4):

| Condition | Strategy |
|---|---|
| Consumer absorbs partials (top-*k*, coarser re-aggregation) | **S5** |
| N/C high, tables small | **S1** on NVLink, **S2** if `D` is small or a single table is required |
| N/C low (weak pre-aggregation) | **S0** — repartition during the scan, no reduction |
| Tables exceed device memory | **S4**, or **S3** if the host has the headroom |
| Consumer is CPU-pinned, or result is host-bound | **S3** |

#### 13.2.4 Reduction is hierarchical, and the primitive is the same at each level

1. **Block → device.** Shared-memory pre-aggregation flushed into the device table (§11.3).
2. **Worker → device class.** CPU workers merge per-worker tables into one; the CPU pool then
   participates in the cross-device step as a *single* participant, not as `n_cores` of them.
3. **Device → final.** S0–S5 above.

Each level is the same merge primitive over the same flat, relocatable table layout (§8.1), which is
what keeps this one piece of code rather than three.

#### 13.2.5 The table kind decides the merge algorithm

- **Perfect hash / direct addressing.** Slot *i* means the same key on every device, so the merge is
  an **elementwise combine with no probing, no hashing and no collisions** — a dense vector add.
  For the Appendix A query this makes cross-device reduction a 6-element elementwise operation.
  Another reason the planner should reach for perfect hashing whenever the key space allows.
- **Open addressing.** Probe-and-merge into the destination, or convert to sorted runs and use S4
  when the tables are large enough that probing thrashes.
- **Partitioned.** Partitions are already disjoint by hash, so corresponding partitions merge
  independently and in parallel — which is what makes S1 natural once the tables are partitioned.

#### 13.2.6 Overlap, correctness, and the things that bite

- **Never barrier-then-reduce.** Start streaming each device's partial table (or each finished
  partition of it) into the reduction as it becomes available, so reduction overlaps the tail of the
  scan. A design that waits for the slowest device before starting pays the reduction in full.
- **Null combination.** With validity bitmaps (§8.2) the rules are explicit and must be written once:
  `SUM` validity is the OR of input validities (null only if no device saw a non-null value);
  `COUNT` adds and is never null; `MIN`/`MAX` take the extreme of the valid inputs; **`AVG` must
  carry `(sum, count)` through the reduction and divide only at the end** — reducing pre-divided
  averages is the classic silent wrong answer.
- **Determinism.** Merge order changes floating-point results, and this is exactly where
  non-determinism becomes visible to users. A deterministic mode requires a fixed reduction order
  (device-id order, fixed-shape tree) at some cost in overlap. This is the concrete form of open
  question §18.3, and the decision belongs before M3.
- **Memory peak.** During reduction, partial tables and the destination coexist. At high cardinality
  that peak, not the steady state, is what triggers OOM — so the reduction is a `meld_status`
  reporting site (§12.4) and a spill trigger, with S4 and S3 as the documented fallbacks.

#### 13.2.7 Scanning out: compaction is not free either

An open-addressed table is **sparse by construction** — capacity is cardinality divided by the target
load factor, so a third to a half of it is empty. It cannot be handed to the next execution unit as
it stands: the consumer would iterate empty slots, and a table with holes is not a valid Arrow array.
So every grouped result is **compacted** on the way out, and that pass has the same shape and many of
the same trade-offs as the reduction above.

The mechanism is the stream compaction of §13.3.4, over the occupancy bitmap: a block-wide scan turns
occupancy into output positions, one atomic per tile reserves the tile's run, and the occupied entries
are gathered into dense key and payload arrays with their validity bitmaps. Same primitive, same
warp-alignment caveat — a surviving slot's output index is not its lane index, so the `__ballot_sync`
shortcut of §8.2 does not apply and validity is staged through shared memory (§13.3.7).

What makes it more than a detail:

- **Cost is proportional to *capacity*, not cardinality.** Compaction reads every slot, empty ones
  included. That puts the load factor on both sides of a trade it is usually discussed on one side
  of: a low load factor buys short probe sequences and pays for it in every scan-out. Somewhere
  around 0.5–0.7 is the usual compromise, and it should be measured rather than assumed.
- **Perfect hashing does not escape it, and can be worse.** Direct addressing makes the *merge*
  trivial (§13.2.5), but capacity is the whole key space, which may be far larger than the number of
  groups actually present. A dictionary with a million codes of which 300 occur means scanning a
  million slots to emit 300 rows. The planner's choice between perfect and open addressing has to price the scan-out,
  not just the probe.
- **Fuse it with the reduction wherever possible.** S1's reduce-scatter and S4's sorted merge already
  touch every entry; emitting compacted output from that pass costs nothing extra, while compacting
  separately costs a second full traversal. Only S2's tree-to-one leaves a distinct final pass.
- **Output order is not deterministic** unless the scan is, for exactly the reason in §13.3.7. For
  `GROUP BY` without `ORDER BY` that is semantically fine; under the deterministic mode of §18.3 it
  is not, and the scan has to run in a fixed order.
- **Spilled and partitioned tables compact per partition**, which is cheaper and parallel, and is
  another reason partitioning early is often better than growing a single table.

#### 13.2.8 Milestone placement

M3 ships the hierarchical reduction for a single GPU plus the CPU pool (levels 1 and 2) with **S2**
across the two — enough to be correct and to exercise the null and determinism rules. M4 adds
multi-GPU and **S1**, since that is where multi-GPU becomes real. **S0** lands with M4's planner work
and is the first thing to measure on a high-cardinality benchmark. **S4** arrives with M6's sort
infrastructure, which it shares. **S5** is a planner pattern-match, cheap once the rest exists.
`meld-bench` (§14.4) should carry a cardinality sweep from N/C $\approx$ $10^6$ down to N/C $\approx$ 1 from M3
onward, because that curve is where the strategy boundaries actually are.

### 13.3 Memory: who allocates, how much, and how the estimate is made

Allocation has been implicit so far — an RMM-compatible pool in a bullet and a bump allocator
mentioned once for string arenas (§8.3). It needs to be explicit, because two of this system's
invariants depend on it: buffers must stay flat and relocatable (§3), and every failure must be an
enumerated status rather than undefined behaviour (§1.4).

#### 13.3.1 Ownership: the executor allocates, kernels sub-allocate

**`meld-exec` owns every allocation. Generated kernels never call an allocator.** They receive
pre-bound buffers through `meld_args`, and where they need space whose size is not known until the
data is seen, they sub-allocate from an **arena the executor supplied**.

| What | Allocated by | When | Mechanism |
|---|---|---|---|
| Input Arrow buffers | The caller / data source | — | Borrowed, never owned. We do not copy to take ownership. |
| Hash tables (aggregation, join build) | Executor | Before launch | Pool, sized per §13.3.2 |
| Output columns of known width and count | Executor | Before launch | Pool |
| Output columns of variable size (strings, lists) | Executor provides the arena; the kernel carves it | During | Tile-scan plus one atomic per tile (§13.3.4) |
| Hash-table overflow, spill partitions | Executor | On status | Pool, then host, then disk |
| Sort scratch, radix histograms | Executor | Before launch | Pool |

The reason to keep allocation host-side is not tidiness. A device-side allocator returning device
pointers would put pointers into places that must stay relocatable, break the memcpy-and-relaunch
fallback of §12.4, and make memory accounting invisible to the scheduler that has to decide about
spilling. The arena is the one sanctioned exception, and it returns **offsets, not pointers**.

#### 13.3.2 Sizing hash tables: sketch, don't guess

Open-addressed tables must be sized before launch, and the estimate that matters is *post-filter*
cardinality in a fused pipeline — which catalog statistics rarely have, since the key is often an
expression.

**HyperLogLog is the right default**, as HeavyDB established: hash the group keys, maintain a
register array, read off an approximate distinct count. Standard error is $\approx$ `1.04/√m`, so `m = 2¹⁴`
registers give under 1% for a few kilobytes of state — negligible against the aggregation itself.
Size the table at `C_est / target_load_factor` with a safety margin.

The subtlety is *when* to run it. A separate estimation pass over the key columns duplicates the
filter and expression work of the pipeline it is estimating. So:

**The sketch rides along with the first morsels rather than running as a separate pass.** Start with
a modestly sized table, maintain an HLL of keys as the first *k* morsels are aggregated, then resize
once — before overflow — using the projected final cardinality. One observation point, no duplicated
work, and it degrades gracefully because a wrong guess costs one rehash rather than a wrong answer.

That observation point is the **same one §13.2.3 already uses** to choose a reduction strategy. One
measurement after *k* morsels drives three decisions at once:

1. how large the hash table should be,
2. whether to pre-aggregate locally or repartition by key (S0 versus S1),
3. whether this unit is heading for a spill.

Retries remain, for the rare case where the sketch was wrong anyway — an `HT_OVERFLOW` status,
a larger table, and a re-run of the affected morsels. Morsel independence means a retry is bounded
work, not a restarted query.

#### 13.3.3 The arena and the bump allocator

Design it now, even though nothing before M3 needs it, because it shapes the ABI.

The executor carves an **arena** from its pool for each unit launch and passes it in `meld_args`:

```c
typedef struct {
  uint64_t base;        // device (or host) address — lives in args, per §6.2
  int64_t  size;        // budget for this unit, NOT all free memory (§13.3.5)
  int64_t  offset;      // atomically bumped; the only mutable field
} meld_arena;

// Returns a byte OFFSET from base, or -1 having set ARENA_OVERFLOW in status.
__device__ int64_t meld_arena_alloc(meld_arena*, int64_t bytes, int64_t align, meld_status*);
```

Properties that matter:

- **Offsets, not pointers.** The flat-buffer invariant (§3) survives, so an arena-backed result is
  still relocatable across address spaces.
- **Bump-only; no free.** The lifetime is the unit. The executor resets or releases the whole arena
  at the unit boundary. A general allocator would be the wrong shape for a query engine, where
  allocation lifetimes are structural.
- **Warp-aggregated atomics.** One `atomicAdd` per warp for the sum of its lanes' requests, then
  lanes carve their slices from the returned base. A per-row atomic would serialize the kernel — this
  is the difference between the arena being usable and being a bottleneck.
- **Overflow is a status, not a crash.** `ARENA_OVERFLOW` (§12.4) → the executor grows the arena and
  re-runs the affected morsels.

Beyond variable-length output, the same arena serves hash-table overflow regions, per-block scratch
that outlives a tile, and join-probe match buffers — which is why it is worth having one mechanism
rather than a special case per site.

#### 13.3.4 Variable-length output: tile-scan, then one atomic per tile

Bump allocation per row is both slow and non-deterministic: the output order depends on which warp
won which atomic, so the same query produces different byte layouts across runs. Arrow output needs
offsets anyway, so the better construction uses the tile primitive we already have (§6.3):

1. Each lane computes its output **length**.
2. A **block-wide exclusive scan** over the tile turns lengths into offsets within the tile.
3. **One atomic** reserves the tile's total from the arena.
4. Lanes write at `tile_base + local_offset`, fully coalesced.

One atomic per tile rather than per row, exact sizing with no wasted space, and a layout that is
deterministic given a deterministic tile assignment. The two-pass alternative — count, allocate
exactly, then write — remains the right choice when the computation is cheap enough that running it
twice beats the scan, and the planner picks between them.

**This is the simple case: one output buffer, and one reservation.** When a unit also *filters*, it
must reserve output rows and output bytes together, because Arrow requires offsets to be monotonically
non-decreasing and two independent atomics do not guarantee that the two orderings agree. §13.3.7
works that case through.

#### 13.3.5 Budgets, not land grabs

It is tempting to hand a unit all remaining device memory as its arena base. That is exactly wrong
for a system whose stated goal is to coexist inside cuDF and Velox (§14): a process that consumes
free memory on sight breaks the host application, other concurrent queries, and any pool it shares.

So the executor assigns a **per-unit budget**: `min(fraction of pool headroom, estimate × safety
factor)`. Allocation goes through an **RMM `device_memory_resource`** so we share cuDF's pool rather
than competing with it, and the spill manager — not the allocator — decides what gives way under
pressure. Headroom policy is configurable, because an embedded deployment and a dedicated one want
different answers.

#### 13.3.6 Failure handling and milestone placement

Every allocation failure is one of the §12.4 status codes and flows into the existing retry ladder:
grow and retry, repartition and recurse, spill to host, fall back to CPU. There is no path where an
allocation failure is an exception, an abort, or a silent truncation — that is the §1.4 rule applied
here.

**Placement.** M3 needs executor-owned pooled allocation, HLL sizing riding along with the first
morsels, and `HT_OVERFLOW` retry — the aggregation milestone cannot be honest without them. The
**arena and bump allocator are specified in the ABI at M1** (a `meld_arena` slot in `meld_args`,
unused and zero-sized) so that adding them later is not an ABI break; they become live at **M2**,
when string output arrives and needs them.

#### 13.3.7 Worked example: `SELECT substr(s, 2, 5) FROM t WHERE cond`

The case that exercises every part of this section, because one fused unit — scan → filter →
project → materialize — must produce an Arrow varchar column whose **three buffers become knowable at
three different moments**:

| Buffer | Size known when |
|---|---|
| Validity bitmap | After the filter — depends on output row count |
| Offsets (`n_out + 1` × int32) | After the filter |
| Data | After `substr` lengths are computed on the *surviving* rows |

**The ordering constraint that catches naive bump allocation.** Reserving output rows and output
bytes with two independent atomics is wrong. Tile A may win rows `[100, 200)` while tile B wins bytes
`[300, 400)` and A wins bytes `[500, 700)` — so `offsets[100..199] ∈ [500, 700)` sits after
`offsets[200..299] ∈ [300, 400)`. Arrow requires offsets to be monotonically non-decreasing, so the
result is **not a valid Arrow array**. Row order and byte order must be reserved together, or not
required to agree at all. That rules out the simplest reading of §13.3.4 and forces a real choice.

**Three strategies; the planner picks per site.**

**P1 — Bounded conservative.** `substr` with a constant length has a static byte bound per row, so
the executor allocates `n_upper × bound` up front and the kernel compacts into it in one pass, with
an optional shrink-to-fit copy at the end. No second pass, no byte atomics. Attractive for small
bounds, wasteful when the filter is selective or the bound is loose. *The bound must be computed in
bytes, not characters*: `substr(s, 2, 5)` under UTF-8 character semantics is up to 20 bytes, not 5 —
getting this wrong is a buffer overrun, so bounds are a property of the byte encoding and are only
emitted when the function can prove one.

**P2 — Single-pass, chunked output.** *Applies when output row order is not required, which for SQL
without `ORDER BY` is the normal case.* Each block emits its own **Arrow chunk**, so monotonicity is
required only within a chunk and the cross-tile ordering problem disappears. Per tile: evaluate the
predicate, compute per-lane output byte lengths, run **two block-wide exclusive scans** (predicate →
local row index and tile row total; masked lengths → local byte offset and tile byte total), then one
atomic each against the block's own counters. The block's output becomes a chunk whose data buffer is
the arena region it carved. One pass over the data, no intermediates, and the output feeds directly
into §6.5's multi-chunk consumption — the downstream unit was already chunk-native.

**P3 — Two-pass exact.** Required when row order must be preserved (an `ORDER BY` downstream, a
positional join, deterministic mode per §18.3) or memory is tight enough that slack is unaffordable.
Pass 1 computes `keep` and `out_len` per input row; a **device-wide exclusive scan** turns them into
exact output row indices and byte offsets; pass 2 writes at exact positions with no atomics at all.
Deterministic, exactly sized, and the classic approach — at the cost of evaluating the predicate and
the length computation twice, or materializing them (`n_in` bytes plus `4 × n_in`) to avoid that.

**Who allocates, in each case:** the executor, per §13.3.1 — P1 and P3 from the pool, P2's data from
the arena. The kernel never allocates; it only carves.

**The arena also removes P3's host round-trip.** Naively, pass 1 ends, the totals come back to the
host, the host allocates, pass 2 launches — a stream sync in the middle of a query. Instead, the
executor pre-reserves an arena and pass 2 bumps it by exactly the scanned totals with a single atomic
from one thread. Allocation policy stays host-side; the reservation does not need a host round-trip.

**Arena-absolute offsets keep chunks valid with no rebasing.** A chunk's data buffer *is* the arena
base, and its offsets are absolute arena offsets. Arrow permits a non-zero first offset — that is how
slices work — so no per-chunk rebasing pass is needed. This is a direct payoff of §13.3.3's decision
to return offsets rather than pointers.

**Where validity bitmaps cost us, stated honestly.** §8.2 argues bitmaps beat sentinel nulls on GPU
because a 32-bit validity word is exactly one warp. Compaction is the case where that does not hold:
after filtering, a surviving lane's *output* index is not its lane index, so `__ballot_sync` no
longer produces the output word directly. The fix is to stage the tile's validity in shared memory
at compacted positions and have one lane per output word emit it — a few extra instructions per tile,
not per row. Worth recording as a real cost of the null representation rather than pretending the
advantage is uniform.

### 13.4 Time budgets and scheduling feedback

Two things elsewhere in this document are asserted without a mechanism: the per-unit watchdog
(§12.4), and the claim that morsel size is the tuning knob that matters most (§13) — stated with no
feedback loop to turn. Both want the same cheap primitive: **read a clock inside the kernel once
every *N* tiles**.

The cost is negligible when amortized. A tile is a few hundred to a few thousand rows, so a read
every 64 tiles is a read every tens of thousands of rows, taken by **one lane per block** and
broadcast through the existing block scratch. Against a kernel doing real work this does not
register.

#### 13.4.1 Which clock, and what it can honestly tell you

| Source | Cost | What it is good for | What it is *not* good for |
|---|---|---|---|
| GPU `clock64()` (`%clock64`) | A few cycles | Relative comparison *within* a block; straggler and skew detection | Wall-clock budgets — it counts SM cycles, and frequency moves with DVFS |
| GPU `%globaltimer` | Higher latency, hence the every-*N* amortization | Wall-clock deadlines, consistent across SMs | Per-block work attribution |
| CUDA events at launch boundaries | Host-side, free | Device throughput, rows/sec per unit | Anything mid-kernel |
| CPU `rdtscp` / `cntvct_el0`, or `steady_clock` at morsel granularity | Negligible | Both budgets and throughput | — |

Elapsed is elapsed, and for a deadline that is exactly what is being budgeted. The one thing not to
do is *derive per-unit device throughput* from per-block elapsed, since blocks are co-resident on each
SM and a block's interval covers time the SM spent on other blocks' warps. Throughput is measured at
launch boundaries with CUDA events instead. Relative comparison between blocks in the same launch is
fine — they face identical conditions — which is what skew detection needs.

#### 13.4.2 Budget enforcement: abandon the morsel, never resume it

**The morsel is the unit of retry. A preempted launch commits nothing and is re-run from scratch
elsewhere.** There is no resume, no progress tracking, and no partial-completion state.

Two checks, at different granularities:

- **Host-side, between launches.** With adaptive sizing (§13.4.3) keeping morsels at roughly
  millisecond scale, the normal case needs no in-kernel timing at all: the executor checks the
  deadline between morsel launches and simply stops dispatching.
- **In-kernel, as a backstop.** For a single morsel that runs away — catastrophic hash skew, a
  pathological string — lane 0 of each block reads `%globaltimer` every *N* tiles, and on expiry sets
  `WATCHDOG` in the status slot and exits without committing.

**Why not resume.** An earlier draft of this section proposed a completed-tile bitmap so a preempted
unit could pick up where it left off. That is wrong, and instructively so:

- It is **incorrect** with block-level pre-aggregation (§11.3). A tile's contributions live in shared
  memory until the block's final flush, so marking tiles complete as they are processed would record
  work that exists only in shared memory. Preempt before the flush and those contributions vanish
  while the bitmap claims they landed — a silent undercount. Making it correct means flushing per
  tile, which destroys the reason pre-aggregation exists.
- It **taxes the common path for a rare one**. `__threadfence()` is a device-wide ordering fence, and
  paying one per tile on a bandwidth-bound kernel is real overhead in service of a path that, by
  definition, almost never runs.
- It would **strand hash-table slot locks**. §11.3.1 claims a multi-word slot by locking its first
  word; abandoning a launch is safe because the partial table is discarded with it, whereas resuming
  into a table containing a lock whose holder no longer exists deadlocks every future probe of that
  slot. Resumption would need locks to be recoverable, which is a much larger problem than it looks.
- It **forces a global progress counter**, and that is the cost paid unconditionally rather than on
  the rare path. Grid-stride gives block *b* the tiles *b, b+G, b+2G, …* — pure arithmetic, no
  coordination. Change the grid size on relaunch and that mapping changes entirely, so per-block
  completion means nothing across launches. Resuming therefore requires either pinning the grid size,
  giving up occupancy-derived sizing, or an `atomicAdd` claim per tile — turning a free arithmetic
  progression into a contended global counter on the hottest loop in the system.
- It is **unnecessary**. The right answer to "restarting a morsel wastes work" is "make morsels
  smaller", and §13.4.3 already has the control loop that does exactly that.

The residual constraint is that discarding a launch must actually discard its effects. Blocks that
finish before the deadline will have flushed, so aborting mid-launch can leave partial contributions
in a device-side aggregate. Two ways to stay honest, and the planner picks: keep morsels small enough
that the whole launch is the commit granularity, or — for a unit whose partial table is per-device and
merged at the end anyway (§13.2) — discard and rebuild that device's partial table. The first is the
default; the second is the fallback when a single morsel cannot be made small enough.

#### 13.4.3 What the measurements are for

1. **Adaptive morsel sizing.** Target a morsel duration — order of milliseconds on GPU, hundreds of
   microseconds on CPU — measure at launch boundaries, and adjust. This replaces the current constant
   with a control loop, and it is the direct answer to morsel size being the knob that matters.
2. **Cross-class stealing that is a calculation, not a heuristic.** §13's tail-stealing needs each
   device's *current* rows/sec **for this unit** — and that ratio is unit-specific, since a
   string-heavy unit has a very different GPU-to-CPU ratio than an arithmetic one. With measured
   throughput the steal decision becomes "will a CPU worker finish this morsel sooner than the GPU
   would reach it?" rather than a guess.
3. **Skew detection.** A block far behind its peers on `clock64()` signals a hot hash bucket or a
   long string run, which can trigger repartitioning before the tail materializes.
4. **Deadline-aware tiering.** With a query time budget, §13.1's decision to compile at all becomes
   answerable: if the remaining budget is smaller than the expected compile time, stay on tier 0.
5. **Attribution for `meld-bench`.** In-kernel phase timing gives per-stage breakdown that external
   wall-clock cannot, which is what makes the oracle-gap analysis in §14.4 actionable rather than a
   single number.

#### 13.4.4 Placement

The deadline field and the `WATCHDOG` status ship at **M1** so the ABI is settled. Budget checks and
per-block timing land at **M3**, alongside the first unit long enough to need them. Adaptive morsel
sizing and measurement-driven stealing land at **M4** with multi-device scheduling, since that is
where a wrong steal decision starts costing real time.

### 13.5 Host-resident projected columns (lazy fetch)

GPU memory is the scarcest resource in the system, and a large fraction of what a query touches is
never computed on — only carried. `SELECT a, b, c, d, e FROM t WHERE f > 10` needs `f` on the device
and nothing else. HeavyDB calls this **lazy fetch**, and it is often the difference between a query
fitting and not fitting.

**The rule.** A column is lazy-eligible for a unit if it appears *only* in that unit's output
projection — never in a filter, a join key, a group key, a sort key, or any argument to an expression
or aggregate. Then it need not be transferred at all: the kernel emits **row indices**, and the column
is gathered from host memory afterwards.

**Keep it explicit in the plan, not hidden in the result.** This is where HeavyDB's version is
painful: lazy fetch is a mode of the result set, so every consumer has to know about it and handle
it. We make it a **`gather` sub-operator with `lazy_fetch` markers on the scan** — an ordinary node in
the plan that shows up in EXPLAIN, is independently testable, and presents a normal dense column to
whatever consumes it. Same lesson as §12.2's transfer operators: encode the decision in the plan
rather than as a hidden runtime state.

**It does not violate the flat-buffer invariant**, and the reason is worth stating because it looks
like it should. The kernel's output buffer contains **integers**, not references — a selection vector.
Nothing in any buffer points at host memory. The *plan* records which columns are lazy and where they
live; the executor resolves that at gather time. Indices are `(chunk, row)` pairs or global offsets
resolved through the chunk table of §6.5, never addresses.

**Selection vectors compose across units.** A column can stay lazy through a whole chain of units as
long as none of them evaluates anything on it — filter narrows the indices, project carries them —
and materializes only at the final output or at a device boundary that needs the values. That is
what makes it worth more than a single-operator optimization.

**Where it applies, and where it cannot.**

| | |
|---|---|
| Scan → filter → project | **Yes.** The canonical case, and the one with the largest win. |
| Join payload columns | **Yes**, and valuable: the probe emits `(build_row, probe_row)` pairs and wide build-side payloads never leave the host. |
| Group-by outputs | **No.** Group keys must be resident to hash, and aggregate arguments to accumulate. Many rows collapse to one group, so row indices do not survive the operator. |
| Sort keys, join keys, anything in an expression | **No**, by definition of the rule. |

**The cost, honestly.** The gather is random access over host memory with poor locality, and it is
paid per output row. Lazy fetch wins when selectivity is low and the column is wide — strings above
all — and loses when a filter passes most rows, where a straight transfer of a contiguous column
would have been cheaper and sequential. So it is a **cost-based decision on estimated selectivity**,
not a rule, and it is a natural user of the runtime feedback in §13.4: measured selectivity after the
first few morsels is a better input than an estimate. Wrong calls are recoverable — materialize the
column and carry on — because the `gather` node is explicit.

Gathering variable-length columns produces a new string arena, which is the machinery of §13.3.4
again, on the host side.

**Placement.** M4, alongside the planner that has to mark the columns and insert the `gather` nodes;
the join-payload case follows at M5 with joins themselves. It is not needed before there is a planner
to make the decision, and it is deliberately not a runtime heuristic hidden inside the scan.

### 13.6 Caching build-side hash tables

Star and snowflake schemas rebuild the same dimension-side tables on every query, and dashboards run
the same shape repeatedly with different fact-side filters. The build is a full pass plus insertion
over data that did not change, which for a small dimension against a fast query is a large fraction
of the total. Caching it is one of the better wins available at M5 — and one of the easier ways to
serve a silently wrong answer.

#### 13.6.1 The key has to be exhaustive

Same rule as the compilation cache (§11.2), same reason (§1.4): **a wrong hit is a wrong answer
served at full speed**, which is the worst failure mode this system has. The key covers:

- the **canonicalized build-side subplan**, not the table name — `dim WHERE region = 'EU'` produces a
  different table from `dim`, and a cache keyed on the relation would confuse them;
- the **key columns and their order**, and the encoding chosen for them (§11.3.1);
- the **join flavour** — inner, semi, anti, outer, null-aware — because they differ in whether null
  keys are inserted at all (§8.2);
- the **layout parameters**: hash function, capacity and load factor, payload set, one-to-one versus
  one-to-many CSR;
- the **data version**, which is the subject of the next part;
- the **dictionary version** for any dictionary-encoded key, since codes are meaningless without the
  dictionary that produced them.

#### 13.6.2 Invalidating what we do not own

We have no storage engine (§1.2), so we cannot observe writes and must not pretend to. Three honest
positions, in preference order:

1. **Content-address by chunk set.** Arrow chunks are immutable in our model, so if the caller gives
   each chunk a stable identity, the build side *is* the set of chunk identities. An append produces
   a different set, hence a different key, hence a miss — invalidation with no protocol, and no way
   to be stale.
2. **Caller-supplied version token.** Where chunk identity is unavailable, the caller passes an opaque
   token it promises to change when the data changes. The contract is explicit and the failure is the
   caller's, which is at least a contract someone can honour.
3. **Session or query scope.** With neither, the cache lives no longer than a context in which the
   data cannot change underneath it.

The default is off unless one of the first two is available. A join cache that guesses at freshness
is a silent-wrong-answer generator, and the win does not justify it.

#### 13.6.3 Host or device: both, and the invariant makes it cheap

Device memory is the scarcest resource in the system — §13.5 exists because of that — so a cached
table sitting in it competes directly with the working set of the query being run. Host memory is
abundant and costs a transfer per use. The answer is **two tiers**: the authoritative copy lives in
host memory, promoted to a device on use and kept there while headroom allows, demoted under pressure
without losing the entry.

This is nearly free for us, and the reason is §3's flat-buffer invariant. The table contains no
pointers, so promoting it is a `memcpy` and nothing else — no fix-ups, no serialization, no rebuild.
It is also why one host copy fans out to several devices, and why a table built on one GPU can be
handed to another over P2P. A design where build tables held device addresses would need a
materially more complicated cache; this is the fourth or fifth place that invariant has paid for
itself, which is the argument for never bending it.

**Eviction is cost-based, not LRU.** What matters is build cost per byte held: a small table that is
expensive to build and frequently probed should be pinned on the device, while a large one that is
cheap to rebuild should not occupy device memory at all. Score entries by estimated rebuild cost
divided by bytes, break ties by recency, and cap the cache at a configured fraction of pool headroom
— the budget rule of §13.3.5 applies here exactly: a cache that consumes free memory on sight breaks
the queries it is meant to accelerate.

**It composes with lazy fetch.** A cached build table whose payload columns are projection-only
(§13.5) caches keys and row identifiers while the payloads stay on the host, which is often most of
the bytes. Wide dimension tables are the common case and benefit most.

#### 13.6.4 When not to cache

When the build side is large relative to the chance of reuse; when it is the output of a pipeline
that will not recur; when the query is one-shot. The planner decides from the same estimates it uses
for broadcast-versus-partitioned (§11.3), and the decision is recorded in the plan so `EXPLAIN` shows
whether a table was built or reused. **Placement:** M5, with joins.

---

## 14. Integration surfaces

### 14.0 Posture: an instrument before a product

Integration matters enormously — it is the distribution strategy, and it is why §4's layering is
strict. But **early integration is not about being a production drop-in**, and the design should not
pretend otherwise.

The first purpose of the cuDF integration is to make the two engines *comparable*: run the same
expression, over the same buffers, on the same device, through cuDF's path and through ours, and
measure the difference. That is an experimentation framework, and it is a genuinely useful artifact
in its own right — it answers "where does cuDF fall short of what is achievable, and why?" whether or
not a single line of Meld ever ships inside cuDF.

Three consequences, and they are not small:

1. **Warm-up cost stops being a constraint.** In experiment mode we can pre-warm caches, compile with
   an expensive pipeline, and even compile *many variants and race them* (§14.4), because we are
   measuring steady-state ceilings, not interactive latency. This is the strongest form of the
   argument in §15.1.1: compile time is not merely non-structural, it is *deliberately spent* during
   the measurement phase.
2. **The adapter is a harness, not a patch.** We build a side-by-side dispatcher that can run either
   path and compare both results and performance, rather than quietly replacing cuDF's dispatch. That
   is a smaller, more honest, more reviewable piece of code, and it is the thing a cuDF maintainer
   would actually want to see first.
3. **Success criteria change.** The first milestone's question is not "are we faster than cuDF?" but "what is the gap
   between cuDF, us, and close-to-ideal — and can we explain it?" A milestone that finds a large
   cuDF-to-ideal gap we cannot yet close is still a successful milestone; it has produced a roadmap.

Production *integration* — API stability, build integration, upstream review — is a deliberate later
phase, entered once the measurements say the gap is worth the integration cost. Production *quality*
is not deferred at all: §1.4 lists the properties that are designed in from M0 because they cannot be
retrofitted, and the harness described below is production infrastructure rather than scaffolding.

### 14.1 cuDF — the first beachhead

cuDF today has two expression paths: `cudf::compute_column` over an `ast::expression` tree
(interpreted — a specialized kernel walks the tree, thread-per-row, with narrow type and operator
support), and a JIT `transform` path (NVRTC + Jitify over a **C++ UDF source string**, ~600 ms cold
compile, ~3 ms cached, ~130 KB per cached kernel; gained ternary and string `find`/`substring` in
25.08).

**The AST path is the right beachhead, not the UDF-string path.** Three reasons:

1. It is already tree-shaped, which is exactly our natural input — no C++ frontend needed.
2. It is currently *interpreted*, so we bring both fusion and compilation: a whole-expression fused
   kernel instead of a tree walk.
3. It is literally "elementwise fusion", the deliverable named in the brief.

The adapter is thin: `cudf::ast::expression` → `expr` dialect → `unit` → compiled kernel, invoked
behind the existing `compute_column` signature over `cudf::table_view`. cuDF column data is already
Arrow-compatible (validity bitmaps included), so there is no marshalling.

Expected wins to validate in weeks 1–12, in order of how much weight they will bear: **kernel count**
(one fused kernel instead of a tree walk or a chain of binaryops), **register allocation** (the
compiler sees the whole expression rather than reserving for the worst case), **CPU portability**
(the same expression, on the same buffers, without a GPU), and **compile latency** (LLVM NVPTX
should be well below NVRTC for a fused expression). Compile latency is the most quotable of the four
but the least load-bearing — see §15.1.1 — and cuDF integration is a distribution strategy rather
than a dependency, so none of the milestones from M3 onward rest on it.

The UDF-string path is addressable later by embedding clang as a frontend, but it is not where our
advantage is, and we should say so rather than over-promise.

**"cuDF on CPU"** falls out at the same moment and for free: the same `expr` tree compiled with
`Target::host()` executes over the same Arrow buffers on CPU. It is a genuinely striking demo and it
costs us one extra backend call, because the whole design is built around that symmetry.

### 14.2 Velox

Velox integrates GPU execution through a `DriverAdapter` that rewrites plans to GPU operators, and
NVIDIA/IBM have built cuDF-backed Velox operators (TableScan, HashJoin, HashAggregation) on exactly
that seam. Two entry points for us, in order of increasing depth:

1. **Expression evaluation** — compile Velox's expression trees into fused units. Same shape as the
   cuDF AST work; largely the same adapter code.
2. **Operator-level** — supply compiled units behind a `DriverAdapter`, letting Velox schedule them.

Velox is milestone M7+, not because it is less valuable but because one beachhead at a time is the
only realistic plan at this headcount.

### 14.3 Standalone

`meld-arrow`: take a Substrait plan and Arrow input, return Arrow output. Exposed as a library, a
CLI, and an ADBC driver. This is what makes end-to-end benchmarking possible without depending on a
host system, and it is how DuckDB/Presto acceleration would eventually plug in (as Sirius does).

### 14.4 `meld-bench` — the experiment harness

Per §14.0, this is a first-class deliverable and not a side benefit. It exists from M1 and grows with
each milestone.

**Three reference points per workload.** For any expression or pipeline, we measure four numbers, not
two:

| Reference | What it is | What the gap to it means |
|---|---|---|
| **Bound** | A computed lower bound: bytes that *must* move (inputs read, outputs written, at the actual selectivity) divided by measured achievable bandwidth on that device. A roofline, compute-bound variants included. | Nobody beats this. Distance from it is total headroom. |
| **Oracle** | A hand-written CUDA (and hand-written AVX-512/NEON) kernel for that specific workload, written once per benchmark shape by a human who is allowed to cheat. | The realistically achievable target. Meld's distance from the oracle is our **codegen debt** — a bug list. |
| **cuDF** | What cuDF does today for the same workload. | Distance from the oracle is the **opportunity**: the thing this project exists to quantify. |
| **Meld** | Our generated code. | Scored against all three. |

Reporting the oracle separately from the bound is what keeps the exercise honest. "cuDF is 3× off the
roofline" is not actionable; "cuDF is 3× off the roofline and a hand-written kernel gets within 1.2×,
and here is the kernel" is a specification.

**Variant racing.** Because warm-up is free in this mode, the harness compiles *many* versions of the
same unit — tile sizes, `linear` vs `tiled` schedule, fusion boundaries, shared-memory
pre-aggregation on/off, unrolling factors, with and without null-count specialization — and races
them on real data. This does three jobs at once:

- it finds the ceiling our own codegen can reach, which is what we actually want to know;
- it produces the training data for the static heuristics that later pick a variant *without* racing
  (open question §18.1);
- it turns "which schedule should the planner choose?" from an argument into a measurement.

In production mode the same machinery degrades to picking one variant from the heuristic and
compiling only that.

**Instrumentation captured per run:** wall time, achieved bandwidth vs device peak, kernel count,
bytes moved (measured, not estimated), registers per thread, spill loads/stores, achieved occupancy,
warp execution efficiency (divergence), L2 hit rate, compile time broken out separately from run
time, and — for correctness — a digest over result values *and* validity bitmaps.

**Differential correctness comes along for free.** The harness already runs both engines on the same
inputs, so comparing results bit-for-bit including validity is the same code path as comparing
performance. The §17 differential testing and this harness are one artifact, not two.

**Workload corpus:** the microbenchmarks from weeks 1–12 (elementwise chains of varying depth and
selectivity), then string predicates (M2), group-by at a sweep of cardinalities and skews (M3), joins
at a sweep of build sizes and match ratios (M5), and TPC-H / ClickBench shapes throughout. Skew and
selectivity sweeps matter more than the headline benchmarks: they are where fused generated code
should beat a library of fixed kernels, and where DogQC-style divergence problems show up.

---

## 15. Milestones

Sized for **1–2 engineers, 12–18 months**. Each milestone has a demo and an exit criterion. The
ordering rule is: *nothing is built before something depends on it*, and every milestone ends with
something a third party could actually use.

### M0 + M1 — the expression compiler (weeks 1–12)

M0 and M1 are one effort, not two phases. An earlier draft had six weeks of feasibility spikes ahead
of twelve weeks of building; that is not how a compiler gets built, it delays the first working
artifact for no reason, and it contradicts §14.4's own claim that the harness and the correctness
tests are one artifact. Measurement is roughly a quarter of the effort and runs *through* the work.

**None of this has a kill criterion, and inventing one would be dishonest.** Linking a runtime library
as bitcode and inlining it is what HeavyDB has done for a decade — the risk is build ergonomics, not
feasibility. Validity bitmaps end to end are what Arrow and cuDF already do. Generated code quality
against NVRTC on elementwise expressions is loads, arithmetic and stores through `ptxas` either way.
These need doing and they take real time, but calling them gates is theatre, and a reader who knows
the domain discounts everything else in the plan on seeing it.

| Weeks | Building | Measuring |
|---|---|---|
| **1–2** | Repo, CMake, pinned + vendored LLVM/MLIR, CI with a CPU runner and one GPU runner. Expression tree (§9.1) with inferred nullability. | **The one measurement needing no compiler:** cuDF's AST path against a hand-written oracle on realistic expressions. A few days; it sharpens everything after. |
| **3–5** | Lowering to `arith`/`scf`, `(value, valid)` pairs, `meld-rt` for a first operator set, CPU ORC backend, GPU NVPTX backend, Arrow buffer access. **The Substrait subset** — `ReadRel`/`FilterRel`/`ProjectRel`, §9.2 — so tests are plan files from the start. **End of week 5: a plan compiles and runs correctly on both targets.** | First numbers for our own output against the same oracle. Expect them to be bad; the point is that they exist and are attributable. |
| **6–8** | Two-level compilation cache with null-count specialization; `tiled` schedule; differential testing against Arrow compute in CI. **Demo 1 lands here** — a Substrait plan on GPU and CPU from one source, needing no cuDF. | Compile latency against NVRTC. Bound/oracle/cuDF/Meld across a growing corpus. Profiling whatever weeks 3–5 exposed. |
| **9–12** | `meld-cudf` behind `compute_column` and **Demo 2**; dictionary comparison and fixed-width string predicates; whatever profiling turned up. | Variant racing, the instrumentation set, and the written report. |

**Also worth an afternoon in week 1, while the CUDA toolchain is fresh:** feed libNVVM a hand-written
LLVM-7-syntax `.ll` and confirm the deprecated **text** reader still exists in the target CUDA
version, and that `-gen-lto` → `nvJitLink` links it against `nvcc -dlto` output. That is the only
thing backend B-text (§11.2) rests on, and it is far cheaper to check now than at M7. Relatedly, the
NVRTC baseline above does double duty: the hand-written CUDA C++ compiled for comparison is what
backend C would emit, and since B-text and C share the NVVM-plus-`ptxas` back half, that one number
is the ceiling for both interop backends — so a single measurement ranks all three candidates in
§11.2.

**Scope.** Fixed-width numerics, bool, date/time and **dictionary codes**, with nulls throughout.
Dictionary-encoded comparison is in and cheap — resolve the literal to a code once on the host, then
integer-compare per row, which needs no string handling in the kernel at all. Fixed-width-output
string predicates (`s = 'x'`, `LIKE 'foo%'`, `strpos`, `length`) are byte loops with no output-sizing
problem and land here if they fit; a fuser that cannot evaluate `WHERE s = 'x'` cannot run a realistic
benchmark corpus. Expressions that *produce* strings are out, and §15.1.2 explains why that is the
boundary that costs something.

**On MLIR: yes, but no custom dialect yet.** Two decisions, not one. Writing `expr` and `unit` as
dialects — TableGen, custom types, verifiers, conversion patterns — is a real investment, and nothing
at this stage justifies it. *Using* MLIR is not that: the expression tree lowers to `arith`, `math`
and `scf`, and the existing conversions carry it to LLVM and NVVM. That is plausibly less code than
hand-rolling IRBuilder calls, and it supplies the textual round-trip, constant folding and CSE via
`arith` canonicalization, a verifier, and `--print-ir-after-all`. The custom dialects of §5 become
worth their weight at M3, when there is structure worth naming — and they then arrive *above* a
lowering that already exists rather than replacing one, which is what keeps §1.4's no-throwaway rule
intact.

- **Demo 1 (week 6):** a Substrait plan executed on GPU and on CPU from one source, bit-identical.
  Needs no cuDF, and no GPU for half of it — which is what makes the independence of §4 concrete
  rather than asserted.
- **Demo 2 (week 10):** cuDF AST expressions, fused and compiled — fewer kernels and a measured gap
  to a hand-written oracle, reported alongside cuDF's gap to the same oracle. *"cuDF on CPU"* falls
  out of the same adapter.
- **Exit:** TPC-H Q6's full predicate + arithmetic fuses into one kernel on both targets, with
  bit-identical results including all-null and mixed-null columns, differential-tested against cuDF
  and Arrow compute; **and a written report quantifying the cuDF-to-oracle gap on the elementwise
  corpus**, which is a successful outcome whether or not we have closed it yet.

### M2 — String-producing expressions (weeks 13–20)

Smaller than it used to be: dictionary comparison and fixed-width-output string predicates landed in
weeks 9–12, so what remains is the half that needs allocation.

- Arrow varchar/large-varchar production: `substring`, `concat`, case folding, and the rest of a
  compiled `LIKE` subset.
- **The arena and bump allocator go live** (§13.3.3), with variable-length output written via
  block-scan plus one atomic per tile and `ARENA_OVERFLOW` retry — and the row/byte co-reservation of
  §13.3.7, since filtering plus string output is where naive bump allocation produces an invalid
  Arrow array.
- Dictionary-preserving projections; string hashing for later milestones.
- cuDF adapter extended to string transforms.
- **Exit:** ClickBench string queries correct on both targets and competitive with cuDF; fuzz-tested
  against Arrow compute for null, empty-string and bitmap-boundary edge cases.

### M3 — First real execution unit: scan → filter → project → group-by/aggregate (weeks 21–32)

- `subop` dialect; the fusion pass; the fusion budget with post-compile register feedback.
- Aggregation hash table: flat, occupancy-bitmap, perfect-hash variant, shared-memory
  pre-aggregation, spill-and-recurse.
- Executor-owned pooled allocation (RMM-backed), HLL sizing riding along with the first morsels, and
  `HT_OVERFLOW` retry (§13.3.2) — the aggregation milestone is not honest without them.
- **Compacting scan-out** (§13.2.7): the table is sparse, so handing it to the next unit means a
  block-scan-and-gather pass, not a copy. Measure it against load factor here, since that trade-off
  is invisible until something consumes the output.
- `meld-exec` v1: morsel scheduler, one GPU plus CPU worker pool, multi-chunk Arrow input.
- **Exit:** TPC-H Q1 end-to-end from a hand-constructed plan, on GPU and on CPU, matching DuckDB
  results exactly; and a bound/oracle/cuDF/Meld comparison across a group-by cardinality and skew
  sweep, with the gaps explained.

### M4 — Planner, placement, multi-GPU (weeks 33–44)

The Substrait *front door* already exists — the `ReadRel`/`FilterRel`/`ProjectRel` subset has driven
the compiler since week 3 (§9.2). What M4 adds is everything that subset deliberately excluded,
which is the part that needs a planner rather than a parser.

- Extend the relation subset to `AggregateRel`, `JoinRel`, `SortRel`, `FetchRel` and set operations,
  and route them through `rel` → `subop` rather than straight to an expression tree.
- Naive normalizer: correct-but-unsophisticated pushdown and decorrelation, so any raw Substrait plan
  runs. Explicitly a placeholder, explicitly swappable.
- Capability analysis; `xfer` operators; static placement; dynamic fallback on `meld_status`.
- **Lazy fetch** (§13.5): mark projection-only columns, insert `gather` nodes, keep them in host
  memory. The planner is the reason this lands here rather than earlier.
- Multi-GPU scheduling; RMM-compatible pooled allocation; cross-device aggregate reduction —
  reduce-scatter (S1) and key repartitioning (S0) per §13.2.8, measured on a cardinality sweep.
- Optional: NVVM/nvJitLink LTO path (backend B) if cuDF integration demands it.
- **Exit:** a Substrait plan emitted by DuckDB or DataFusion for Q1 and Q6 runs end-to-end; a
  fault-injection test forcing `HT_OVERFLOW` mid-query completes correctly on CPU with identical
  results.

### M5 — Joins (weeks 45–56)

- Equi hash join: perfect-hash and baseline, build and probe as separate units, CSR one-to-many,
  semi / anti / left / right / full outer, null-aware anti-join. The CSR one-to-many inner join is
  already running on both targets (§11.3), with the build on the host rather than as a unit of its
  own, which is what the rest of this item is still for.
- Multi-GPU broadcast and hash-partitioned strategies.
- **Build-table caching** (§13.6): two-tier host/device with cost-based eviction, and off by default
  unless the caller supplies chunk identity or a version token.
- Probe fusion into the consuming pipeline (the payoff: `lineitem` touched once in Q3/Q5).
- **Exit:** TPC-H SF100 Q3, Q5, Q10 on GPU, correct against DuckDB and competitive against a
  published GPU baseline.

### M6 — Sort, top-k, window functions (weeks 57–64)

- CUB-backed segmented sort; morsel-parallel CPU merge sort; top-*k*.
- Window: partitioning, ordering, `ROW_NUMBER`/`RANK`/`DENSE_RANK`, ROWS-frame aggregates on GPU via
  segmented scan; **RANGE frames with complex peer groups pinned to CPU by the capability model** —
  this is the milestone where §12 gets exercised in anger rather than in a test.
- **Exit:** a TPC-DS window subset runs, with EXPLAIN correctly showing the CPU/GPU split.

### M7+ — Stretch

Velox adapter; **backend C — the CUDA C++ emitter** (§11.2), giving LTO across the cuDF boundary via
NVRTC → LTO-IR → nvJitLink, and shipping the "show me the CUDA for this unit" view as an
observability feature on the way; **backend B-text** (LLVM-7-syntax NVVM IR to libNVVM) where the
C++ frontend's latency or semantic drift proves costly; adaptive tier-0/tier-1 switching;
decimal128; nested types; DogQC-style lane refill; a Flying-Start-class fast baseline backend; AMD
via the target abstraction.

### 15.1 The minimum credible path

If the schedule slips — and at this headcount it will — the path that still produces something
genuinely valuable is **the expression compiler (weeks 1–12) → M3**, i.e.:

> a modular JIT that fuses elementwise expressions and group-by aggregations, runs them on GPU or
> CPU from one IR with correct Arrow null semantics, plugs into cuDF for side-by-side measurement,
> and reports where cuDF sits relative to hand-written-ideal on those workloads.

That is a useful, publishable, adoptable artifact on its own — and note that the *measurement* half
of it has standalone value even in the worst case where our generated code never reaches the oracle:
a rigorous map of where a production GPU engine leaves performance on the table is a contribution by
itself. Every later milestone builds on it without rework. M2 (string *production*) is the first thing to cut if forced, at the cost of
some real-workload relevance — though dictionary comparison and fixed-width string predicates land in
weeks 9–12 and do not depend on it; Independent end-to-end demos no longer depend on M4 at all, since the Substrait subset lands in week 3 and Demo 1 needs no host system.

### 15.1.1 Compile latency: an advantage, not a headline

Two things are true at once and were previously conflated. Compile latency is **not** the headline
claim against cuDF's throughput — nothing structural depends on it, the ABI and the layering are
indifferent to it, and the CPU story has no PTX or driver JIT in the path at all. But it *is* a real
capability difference that holds even at throughput parity, and §15.1.2 counts it among the reasons
this is worth building regardless.

**The mechanism matters, because it makes the expectation credible rather than hopeful.** NVRTC's
~600 ms is mostly *C++ frontend* — parsing headers and instantiating templates that Jitify drags in —
not code generation. Starting from an expression tree there is no parse at all. That is a structural
reason to expect an order of magnitude, not a hope for a better optimizer.

**And what it buys is more than saved seconds.** Compilation cheap enough to ignore widens the set of
queries where compiling is worth doing at all: cuDF's own guidance puts the break-even near a billion
rows when compilation is paid at run time, and recommends pre-populating the kernel cache in
production images precisely because cold compiles hurt. Tens of milliseconds moves that break-even
down an order of magnitude, removes the cache-warming burden, and — the case a cache fundamentally
cannot help — stops the long tail of novel expressions from hurting. Interactive sessions, notebooks,
short-lived processes and test suites all live in that tail.

If the measurement comes back worse than expected, three things change and none of them is the plan:
which claim leads the cuDF conversation; how early §13.1's tier-0 adaptive execution matters, since
interactive latency is where compile time bites; and how hard we lean on cache pre-population.

### 15.1.2 What this is worth even at parity

Beating cuDF on throughput would be good, and the weeks 1–2 measurement says whether the room is
there. The case does not depend on it, which is worth stating because "we might not be faster" is
otherwise read as "we might have wasted the time."

- **Parity is the bar.** Matching cuDF's generated code quality while adding what follows is a good
  outcome. Being materially *slower* is a bug to diagnose, not a verdict — both paths end in the same
  PTX assembler, so a shortfall has a specific cause, and you profile it and fix it.
- **It is a standalone artifact, and that is the point.** Experiments that mean changing code
  generation are slow inside cuDF and fast inside a small library you own: no ABI or release-cadence
  constraints, no need for a change to be acceptable upstream, and freedom to try schedules, null
  strategies or targets cuDF has no reason to want. Independence also makes measurement cleaner —
  cuDF becomes a baseline rather than the thing we are embedded in and confounded by.
- **Cheaper warm-up** (§15.1.1), which cuDF cannot match without giving up its C++ frontend.
- **It does things cuDF cannot**, starting with running the same expression on CPU from the same
  source, and including an expression builder with inferred nullability and registry-resolved
  operations rather than C++ source strings or hand-managed AST node lifetimes.
- **It is required anyway.** This is the bottom of the stack for everything in §4 above it.

The claim worth holding onto: *cuDF integration is a distribution strategy, not a dependency.* Every
milestone from M3 onward stands on the standalone path, and M4 exists precisely so end-to-end demos
need no host system.

### 15.1.3 Why the string boundary runs through strings, not around them

"No strings until M2" was the wrong line. String predicates are elementwise expressions and are where
strings matter most in analytics. The axis that actually costs something is **whether the output needs
allocating**: `d = 'US'` on a dictionary column is an integer compare, `s = 'x'` and `LIKE 'foo%'` are
byte loops with fixed-width results, and none of those need the arena. `substr` and `concat` do, and
that machinery — length pass, block scan to offsets, one atomic per tile, plus the row/byte
co-reservation of §13.3.7 — is what M2 is actually for.

---

## 16. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| **LLVM/MLIR build weight and API churn.** MLIR's API is not stable; a 1–2 person team can lose weeks to rebases. | High | Pin one LLVM revision and move deliberately, at most twice a year. Depend on the narrowest set of dialects. Keep our dialects' TableGen simple. Wrap MLIR behind the builder facade so churn touches `meld-jit` internals only, never embedders. |
| **Generated code is slower than hand-tuned CUDA.** The recurring finding in the literature. | Medium | **A bug to diagnose, not an outcome to accept** — both paths end in the same PTX assembler, so a shortfall has a specific cause. Measured from week 3 against NVRTC and a hand-written oracle, so it is localized rather than mysterious. The tile schedule plus the primitive registry (§7.5): call CUB/cuDF where they win, synthesize where fusion wins. Benchmark per milestone, not at the end. |
| **Compile latency fails to beat NVRTC.** | Low | Not structural — see §15.1.1. NVRTC's cost is dominated by a C++ frontend we do not have, so a miss would be surprising. It would change which claim leads, pull tier-0 adaptive execution earlier, and raise the value of cache pre-population. |
| **Register pressure in large fused kernels.** | Medium | Explicit fusion budget with post-compile feedback (§7.4); deliberate unit splitting. |
| **cuDF upstream reluctance.** | Medium | Be a shim, not a fork. Keep the dependency footprint to `meld-jit` + `meld-rt` with no MLIR in the public headers. Lead with compile-latency and kernel-count numbers, which are their stated pain points. |
| **`substrait-mlir-contrib` is WIP with no stability guarantees.** | Low | Already off the critical path: the week-3 subset (§9.2) walks protobuf directly and needs no dialect at all. It matters only for M4's wider relation coverage, where a direct protobuf → `rel` importer remains the fallback and is fully under our control. |
| **No route to LTO with nvcc-compiled cuDF/CUB device code.** | Low | Two independent fallbacks reach it (§11.2). C emits CUDA C++ to NVRTC; B-text emits LLVM-7-syntax NVVM IR to libNVVM. Their risks are uncorrelated — C's interface is stable but routes intent through a C++ frontend, B-text has near-zero semantic divergence but rests on a reader NVIDIA documents as deprecated. Losing either costs latency or divergence margin, not the interop story. |
| **CPU/GPU result divergence.** Expensive and insidious. | Medium | Every `meld-rt` function tested on both targets against identical expectations; differential testing against DuckDB/cuDF/Arrow in CI from M1 onward; a documented floating-point determinism policy (aggregation order is not stable across devices — say so explicitly and offer a deterministic mode). |
| **Scope: "must support everything."** | High | The capability model (§12) makes partial support a *feature* rather than a failure: anything not supported on GPU runs on CPU, and the plan says so. That is the mechanism that lets us ship before we are complete. |

---

## 17. Testing, benchmarking, observability

- **Differential testing** against DuckDB (semantics), cuDF (GPU results), and Arrow compute
  (expressions), from M1 onward, in CI. Every result compared including validity bitmaps, not just
  values. This is the *same artifact* as the experiment harness (§14.4) — it already runs both
  engines over the same inputs, so comparing correctness and comparing performance are one code path.
  Build it once.
- **Null fuzzing.** Generated expression trees over columns with all-null, no-null, and mixed-null
  patterns, plus bitmap-boundary offsets (slices starting at bit 3 of a word, etc.). This is where
  bitmap bugs hide, and it is cheap insurance.
- **CPU/GPU equivalence** as a first-class test axis: every unit test runs on both targets.
- **Benchmarks:** TPC-H (SF10/100), ClickBench, TPC-DS subset, plus microbenchmarks for compile
  latency, fusion effectiveness (kernels per query), and register/occupancy.
- **Observability:** every stage dumps MLIR (text and bytecode). `meld-opt` and `meld-translate`
  tools mean any stage can be replayed from a file. EXPLAIN ANALYZE is the plan module with metrics
  attached as attributes — placement, estimated vs actual rows, compile time, kernel time, registers,
  spill bytes, fallback events — emitted as both MLIR and JSON.

---

## 18. Open questions

1. **Tile size and schedule selection.** Static heuristic, autotuning, or runtime feedback? Starting
   position: static heuristic keyed on column count and operator mix, with measured occupancy fed
   back into the cache entry. The variant racing in §14.4 generates the data to fit that heuristic
   against, so this question should be answerable with measurements rather than argument by M3.
2. **How much does `subop` need to differ from LingoDB's?** Worth a close read of their dialect before
   M3 rather than inventing in parallel. Their design is published and battle-tested; ours adds
   placement and the unit layer.
3. **Floating-point determinism.** Aggregation order differs between CPU and GPU and between runs,
   and **cross-device reduction order (§13.2.6) is where this becomes visible to users** rather than
   merely true. Proposal: document non-determinism as the default, offer an opt-in deterministic mode
   (fixed-shape reduction tree in device-id order, optionally compensated summation) at a stated cost
   in overlap. Needs a decision before M3, because the reduction lands there.
4. **Spill policy.** How aggressively to spill versus re-partition versus fall back to CPU. Needs
   data from M3/M5.
5. **Is `expr` genuinely reusable standalone?** If yes, a fourth tiny library (`meld-expr`) below
   `meld-jit` might be the cleanest thing to offer Velox. Decide at M7.
6. **Decimal128 timing.** Deferred past 12 months, but TPC-DS and any finance workload need it, and
   128-bit arithmetic on GPU is not free. Revisit at M5.

---

## Appendix A — A query's lifetime

One query, every stage, with the IR each stage actually produces. This is the concrete version of
§5 and the best available check that the dialects hold together.

```sql
SELECT l_returnflag,
       l_linestatus,
       sum(l_extendedprice * (1 - l_discount)) AS revenue,
       count(*)                                AS cnt
FROM   lineitem
WHERE  l_shipdate <= DATE '1998-09-02'
GROUP  BY l_returnflag, l_linestatus
```

A TPC-H Q1 shape, chosen because it exercises the decisions that matter: a nullable filter, null
propagation through arithmetic, two dictionary-encoded group keys (so the perfect-hash path applies),
and two accumulators with different null behaviour — `SUM` is nullable, `COUNT` never is.

---

### A.1 Substrait in

Abbreviated textproto. Note that the producer has already pushed the predicate below the aggregate;
per §1.3 we assume an optimized plan and the naive normalizer has nothing to do here.

```textproto
extensions { extension_function { function_anchor: 12  name: "lte:date_date"  } }
extensions { extension_function { function_anchor: 7   name: "multiply:fp64"  } }
extensions { extension_function { function_anchor: 9   name: "subtract:fp64"  } }
extensions { extension_function { function_anchor: 3   name: "sum:fp64"       } }
extensions { extension_function { function_anchor: 5   name: "count:"         } }

relations { root { input { aggregate {
  input { filter {
    input { read {
      named_table  { names: "lineitem" }
      base_schema  { names: ["l_returnflag","l_linestatus","l_extendedprice",
                             "l_discount","l_shipdate"] }
    } }
    condition { scalar_function {
      function_reference: 12
      arguments { value { selection { direct_reference { struct_field { field: 4 } } } } }
      arguments { value { literal { date: 10471 } } }        # 1998-09-02
    } }
  } }
  groupings { grouping_expressions { selection { direct_reference { struct_field { field: 0 } } } }
              grouping_expressions { selection { direct_reference { struct_field { field: 1 } } } } }
  measures  { measure { function_reference: 3 arguments { value { scalar_function {
                function_reference: 7                        # l_extendedprice * (1 - l_discount)
                arguments { value { selection { direct_reference { struct_field { field: 2 } } } } }
                arguments { value { scalar_function {
                  function_reference: 9
                  arguments { value { literal { fp64: 1.0 } } }
                  arguments { value { selection { direct_reference { struct_field { field: 3 } } } } }
                } } }
              } } } } }
  measures  { measure { function_reference: 5 } }            # count(*)
} } }
```

### A.2 `substrait` dialect — mechanical import

One op per protobuf message, no semantics attached. This layer exists so that import/export is
round-trippable and testable in isolation; everything interesting happens on the way out of it.

```mlir
%0 = substrait.read @lineitem
       ["l_returnflag", "l_linestatus", "l_extendedprice", "l_discount", "l_shipdate"]
%1 = substrait.filter %0 { substrait.scalar_fn @"lte:date_date"(%arg[4], #substrait.date<10471>) }
%2 = substrait.aggregate %1
       groupings = [[%arg[0]], [%arg[1]]]
       measures  = [ @"sum:fp64"(@"multiply:fp64"(%arg[2],
                                   @"subtract:fp64"(#substrait.fp64<1.0>, %arg[3]))),
                     @"count:"() ]
```

### A.3 `rel` dialect — logical algebra, typed, nullability in the type

The importer resolves the function anchors against the catalog and attaches types. `l_returnflag`
and `l_linestatus` come back dictionary-encoded from the scan, which is what later unlocks perfect
hashing; `l_shipdate` is nullable, so the predicate is `!expr.nullable<i1>` and SQL's
three-valued logic is now explicit in the type system rather than implied.

```mlir
func.func @q1() -> !rel.table<...> {
  %0 = rel.read @lineitem
       : !rel.table<l_returnflag:    !expr.dict<i8>,
                    l_linestatus:    !expr.dict<i8>,
                    l_extendedprice: !expr.nullable<f64>,
                    l_discount:      !expr.nullable<f64>,
                    l_shipdate:      !expr.nullable<date32>>

  %1 = rel.filter %0 {
  ^bb0(%t: !rel.tuple):
    %sd  = rel.col %t["l_shipdate"]              : !expr.nullable<date32>
    %lit = expr.constant #expr.date<10471>       : date32
    %p   = expr.lte %sd, %lit  {null = #expr.strict}
         : (!expr.nullable<date32>, date32) -> !expr.nullable<i1>
    rel.yield %p
  }

  %2 = rel.aggregate %1 {
  ^bb0(%t: !rel.tuple):
    %rf  = rel.col %t["l_returnflag"]            : !expr.dict<i8>
    %ls  = rel.col %t["l_linestatus"]            : !expr.dict<i8>
    %ep  = rel.col %t["l_extendedprice"]         : !expr.nullable<f64>
    %dc  = rel.col %t["l_discount"]              : !expr.nullable<f64>
    %one = expr.constant 1.0                     : f64
    %omd = expr.sub %one, %dc  {null = #expr.strict} : (f64, !expr.nullable<f64>)
                                                    -> !expr.nullable<f64>
    %rev = expr.mul %ep,  %omd {null = #expr.strict} : (!expr.nullable<f64>, !expr.nullable<f64>)
                                                    -> !expr.nullable<f64>
    rel.yield groups = [%rf, %ls],
              aggs   = [#rel.agg<sum>        %rev,     // nullable: NULL if no non-null input
                        #rel.agg<count_star>       ]   // never_null
  } : !rel.table<l_returnflag: !expr.dict<i8>, l_linestatus: !expr.dict<i8>,
                 revenue: !expr.nullable<f64>, cnt: i64>
  return %2
}
```

### A.4 `subop` dialect — physical, with data structures and placement chosen

Three decisions land here, all of them visible in the IR rather than buried in a scheduler:

1. **Data structure.** `l_returnflag` and `l_linestatus` are dictionary-encoded with cardinality 3
   and 2, so the key space is 6 — dense and tiny. The planner selects **perfect hashing** (direct
   addressing, §11.3): no probing, no collisions, no divergence.
2. **Placement.** Every operator reports `supported` on GPU with a lower cost than CPU, so the whole
   pipeline is pinned to `gpu:0` and no `xfer` operators are needed.
3. **Breaker.** `ht_upsert` is a pipeline breaker, so the table scan that reads results back out is a
   separate strand.

```mlir
#gpu = #meld.target<gpu:0>

func.func @q1_physical() {
  %ht = subop.create_ht {
          kind      = #subop.perfect_hash,          // key space is dense and small
          key_space = 6 : i64,                      // |returnflag| × |linestatus| = 3 × 2
          keys      = [#subop.key<dict<i8>, card = 3>, #subop.key<dict<i8>, card = 2>],
          aggs      = [#subop.agg<sum,   !expr.nullable<f64>>,
                       #subop.agg<count, i64>]
        } : !subop.hashtable<[i8, i8] -> [f64?, i64]>

  %s = subop.scan @lineitem
         columns = ["l_returnflag","l_linestatus","l_extendedprice","l_discount","l_shipdate"]
         {target = #gpu} : !subop.stream

  %f = subop.filter %s {target = #gpu} {
  ^bb0(%t: !subop.tuple):
    %sd = subop.col %t["l_shipdate"] : !expr.nullable<date32>
    subop.yield expr.lte %sd, expr.constant #expr.date<10471>
  } : !subop.stream

  %m = subop.map %f -> "revenue" {target = #gpu} {
  ^bb0(%t: !subop.tuple):
    %ep  = subop.col %t["l_extendedprice"]
    %dc  = subop.col %t["l_discount"]
    %omd = expr.sub expr.constant(1.0 : f64), %dc
    subop.yield expr.mul %ep, %omd : !expr.nullable<f64>
  } : !subop.stream

  subop.ht_upsert %ht, %m                            // ← pipeline breaker
        keys    = ["l_returnflag", "l_linestatus"]
        updates = [#subop.agg<sum> "revenue", #subop.agg<count>]
        {target = #gpu, combine = #subop.atomic}

  %out = subop.ht_scan %ht {target = #gpu} : !subop.stream
  subop.materialize %out -> @result {format = #meld.arrow, target = #gpu}
  return
}
```

### A.5 `unit` dialect — after fusion

The fusion pass (§7.1) collapses `scan → filter → map → ht_upsert` into **one** unit, and the
breaker splits `ht_scan → materialize` into a second. Nothing between the scan and the hash table is
written to memory.

The `unit` level is where the ABI becomes explicit — sources, sinks, the loop, the schedule — and it
is the level a human debugs and an embedder targets. Note that no SSA construct, address space or
`getelementptr` has appeared yet, and none will until §A.6.

```mlir
unit.func @q1_agg(%args: !unit.args)
    attributes {
      schedule = #meld.tiled<rows_per_thread = 4, block = 256>,
      target   = #meld.target<gpu:0>,
      sources  = [#unit.chunked<@lineitem>],        // all resident chunks, one launch (§6.5)
      sinks    = [#unit.ht<@agg0>]
    } {
  %rf = unit.source_column %args[0] : !unit.column<dict<i8>>
  %ls = unit.source_column %args[1] : !unit.column<dict<i8>>
  %ep = unit.source_column %args[2] : !unit.column<f64?>
  %dc = unit.source_column %args[3] : !unit.column<f64?>
  %sd = unit.source_column %args[4] : !unit.column<date32?>
  %ht = unit.sink_ht       %args[5] : !unit.ht<[i8, i8] -> [f64?, i64]>

  // 6 slots fits in shared memory trivially, so pre-aggregate per block and flush once (§11.3).
  %local = unit.ht_local %ht {slots = 6 : i64, scope = #unit.block}
         : !unit.ht<[i8, i8] -> [f64?, i64]>

  unit.for_each_tile %row {
    %d = unit.load %sd[%row] : !unit.value<date32?>        // carries its validity bit
    %keep = unit.lte %d, unit.constant(#expr.date<10471>)  // strict: NULL in, NULL out
    unit.if %keep {                                        // NULL predicate ⇒ not taken (SQL)
      %e   = unit.load %ep[%row] : !unit.value<f64?>
      %c   = unit.load %dc[%row] : !unit.value<f64?>
      %omd = unit.sub unit.constant(1.0 : f64), %c
      %rev = unit.mul %e, %omd                             // validity = e.valid & c.valid

      %k0   = unit.dict_code %rf[%row] : i8                // dictionary code, not the string
      %k1   = unit.dict_code %ls[%row] : i8
      %slot = unit.ht_slot %local, [%k0, %k1]              // perfect hash: k0 * 2 + k1, no probe
            : index

      unit.agg_add %local[%slot, 0], %rev                  // SUM: value and validity both updated
      unit.agg_inc %local[%slot, 1]                        // COUNT: never null
    }
  }
  unit.ht_flush %local -> %ht                              // one block-level flush, atomic
  unit.return
}

unit.func @q1_readout(%args: !unit.args)
    attributes { schedule = #meld.linear, target = #meld.target<gpu:0>,
                 sources = [#unit.ht<@agg0>], sinks = [#unit.arrow<@result>] } {
  // 6 rows out: scan occupied slots, decode dictionary codes, write Arrow buffers + validity bitmap
  ...
}
```

### A.6 Lowered — `scf` + `arith` + `llvm` + `nvvm`

Excerpts only, chosen to show the three mechanisms the design rests on. SSA appears here for the
first time, and it is LLVM's problem rather than ours (§11.2, *The emitter shim*).

**The per-block chunk resolution of §6.5** — one binary search per block, not per row:

```mlir
llvm.func @q1_agg(%args: !llvm.ptr<1>) attributes {nvvm.kernel, nvvm.maxntid = [256]} {
  %bid    = nvvm.read.ptx.sreg.ctaid.x  : i32
  %nctas  = nvvm.read.ptx.sreg.nctaid.x : i32
  %tid    = nvvm.read.ptx.sreg.tid.x    : i32
  %shmem  = llvm.mlir.addressof @__meld_block_scratch : !llvm.ptr<3>

  scf.for %tile = %bid to %total_tiles step %nctas {
    %is_t0 = arith.cmpi eq, %tid, %c0 : i32
    scf.if %is_t0 {                                  // resolve tile → chunk once per block
      %c = llvm.call @meld_upper_bound_i64(%tile_prefix, %n_chunks, %tile) : (...) -> i64
      llvm.store %c, %shmem : i64, !llvm.ptr<3>
    }
    nvvm.barrier0
    %chunk = llvm.load %shmem : !llvm.ptr<3> -> i64  // uniform across the block, no divergence
    %bases = llvm.getelementptr %args[%chunk, %c0] : (!llvm.ptr<1>, i64, i32) -> !llvm.ptr<1>
    ...
```

**The validity bitmap load of §8.2** — one 32-bit word is exactly one warp:

```mlir
    %word_i = arith.shrui %row,   %c5  : i64          // row / 32
    %vword  = llvm.load  %sd_valid[%word_i] : !llvm.ptr<1> -> i32
    %bit    = arith.andi  %row,   %c31 : i64          // row % 32
    %shifted= arith.shrui %vword, %bit : i32
    %d_ok   = arith.trunci %shifted    : i32 to i1    // one coalesced load serves 32 lanes
    %d_val  = llvm.load %sd_values[%row] : !llvm.ptr<1> -> i32
```

**The accumulate** — into shared memory, so global traffic is one flush per block, not one per row:

```mlir
    %slot_p = llvm.getelementptr %local_sums[%slot] : (!llvm.ptr<3>, index) -> !llvm.ptr<3>
    llvm.atomicrmw fadd %slot_p, %rev monotonic : !llvm.ptr<3>, f64
    %cnt_p  = llvm.getelementptr %local_cnts[%slot] : (!llvm.ptr<3>, index) -> !llvm.ptr<3>
    llvm.atomicrmw add  %cnt_p, %c1  monotonic : !llvm.ptr<3>, i64
  }
  // flush: 6 slots × 2 aggregates, one atomic per occupied slot per block
```

### A.7 The same unit on CPU

The identical `unit.func` from §A.5, recompiled for `Target::host()`. The only differences are the
launcher's `(start, stride) = (0, 1)` and the tile lowering to a SIMD strip — the code generator,
the null semantics, and the hash table layout are the same objects (§10).

```mlir
llvm.func @q1_agg(%args: !llvm.ptr, %tid_start: i64, %tid_stride: i64,
                  %row_begin: i64, %row_end: i64, %status: !llvm.ptr) {
  scf.for %tile = %row_begin to %row_end step %c1024 {
    %vword = llvm.load %sd_valid[...] : !llvm.ptr -> i64    // 64 lanes per word here
    scf.for %i = %c0 to %c1024 step %c1 {                   // vectorizes: constant trip count,
      ...                                                   // noalias, no early exit
    }
  }
}
```

### A.8 What each stage decided

| Stage | Decision made here | Recorded as |
|---|---|---|
| `substrait` → `rel` | Types and nullability resolved; dictionary encoding discovered from the catalog | Types in the IR |
| `rel` | Naive normalizer runs (a no-op on this already-optimized plan) | — |
| `rel` → `subop` | **Perfect hash** over a 6-slot key space, from dictionary cardinalities | `kind = #subop.perfect_hash` |
| `rel` → `subop` | **Placement**: whole pipeline on `gpu:0`, no transfers needed | `#meld.target<gpu:0>` |
| `subop` → `unit` | **Fusion**: scan+filter+map+upsert into one kernel; breaker splits off the read-out | Two `unit.func`s |
| `subop` → `unit` | **Fusion budget** (§7.4) checked: 5 source columns, ~12 live values — well inside | Compiled, then register count fed back |
| `unit` | **Schedule**: tiled, 256×4, and block-level pre-aggregation because 6 slots fit in shared memory | `schedule`, `unit.ht_local` |
| `unit` → LLVM | **One launch over all resident chunks** (§6.5), so one hash table and no cross-chunk merge | chunk table in `!unit.args` |
| backend | PTX via NVPTX, or CUDA C++ via the shim; cached on the §11.2 key | cubin in the module cache |

---

## Appendix B — Glossary

| Term | Meaning |
|---|---|
| **Execution unit** | A maximal fused strand of work between two pipeline breakers; compiles to exactly one kernel with the §3 signature. |
| **Morsel** | The scheduling quantum: a row range of one or more Arrow chunks, assigned to one worker. |
| **Tile** | A block of rows processed cooperatively — a thread block on GPU, a SIMD strip on CPU. |
| **Pipeline breaker** | An operator that must consume all input before producing output; delimits units. |
| **Schedule** | `linear` (grid-stride / scalar) or `tiled` (block-cooperative / strip-mined). |
| **Validity bitmap** | Arrow's null representation: one bit per value, LSB-first, 1 = valid. The *only* null representation in this system. |
| **Flat buffer** | A buffer whose payload contains no pointers, so it is valid in any address space. |
| **Capability** | Per-operator, per-target answer to "can this run here, and at what cost?" |

## Appendix C — References

**Systems**
HeavyDB (Apache-2.0) · HyPer · Umbra · LingoDB · Proteus · DuckDB · Velox · cuDF / RAPIDS ·
Sirius · Theseus · BlazingSQL · Apache Arrow · Substrait · MLIR / LLVM

**Papers**
Neumann, *Efficiently Compiling Efficient Query Plans for Modern Hardware*, VLDB 2011 ·
Leis et al., *Morsel-Driven Parallelism*, SIGMOD 2014 ·
Leis et al., *Efficient Processing of Window Functions in Analytical SQL Queries*, VLDB 2015 ·
Kersten et al., *Everything You Always Wanted to Know About Compiled and Vectorized Queries*, VLDB 2018 ·
Kersten et al., *Tidy Tuples and Flying Start*, VLDB Journal 2021 ·
Chrysogelos et al., *HetExchange*, VLDB 2019 ·
Funke et al., *Pipelined Query Processing in Coprocessor Environments*, SIGMOD 2018 ·
Funke & Teubner, *Data-Parallel Query Processing on Non-Uniform Data* (DogQC), VLDB 2020 ·
Shanbhag et al., *A Study of the Fundamental Performance Characteristics of GPUs for Database Systems* (Crystal), SIGMOD 2020 ·
Shanbhag et al., *Tile-based Lightweight Integer Compression in GPU*, SIGMOD 2022 ·
Jungmair et al., *Designing an Open Framework for Query Optimization and Compilation* (LingoDB), VLDB 2022 ·
Jungmair & Giceva, *Declarative Sub-Operators for Universal Data Processing*, VLDB 2023 ·
Kroviakov et al., *Heterogeneous Intra-Pipeline Device-Parallel Aggregations*, DaMoN 2024 ·
Kabadzhov et al., *From Custom-Fit to Portable: Bridging the Gap Between Synthesized and Engineered GPU Query Execution*, arXiv 2607.07632, 2026

**Documentation**
NVVM IR Specification · libNVVM API · nvJitLink · MLIR GPU/NVVM dialects · Arrow columnar format ·
Substrait specification
