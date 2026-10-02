# Meld — A Modular JIT Compiler and Execution Runtime for Data Analytics

Meld consumes Substrait plans. This document defines the MLIR dialect that sits directly below that
front end, and shows how its plans run on three backends:

- the **GPU**, through existing cuDF functionality: its expression JIT, its relational library
  calls, and its kernel cache for kernels Meld generates;
- the **GPU**, through Meld's own compiler, which lowers plans through MLIR to LLVM IR and
  (most likely) compiles them with LLVM's NVPTX backend;
- the **CPU**, through Meld's compiler, which lowers plans through MLIR to LLVM IR and JIT-compiles
  them with LLVM's ORC.

**Semantics.** The cuDF team is expected to adopt SQL semantics for its expressions. Until then,
remaining differences between cuDF's and Meld's expression semantics are ignored.

**Sources.** cuDF 26.12 as of 2026-09-12. Nothing here is built yet. The syntax below is
illustrative, not a specification.

---

## 1. The dialect

### 1.1 Principles

- **Faithful to Substrait, in Meld's own namespace.** The `meld` dialect models the Substrait
  subset Meld accepts, and plans export back to Substrait protobuf. Placement, which Substrait has
  no field for, is one more op in the same dialect, exported as an extension relation.
- **Function identity stays whole.** A call refers to a function declaration whose URN names its
  namespace. It keeps the name, signature and option preferences, and is never resolved in the
  dialect: each backend resolves functions in its own lowering. Namespaces other than Substrait's,
  such as cuDF's AST operators, use Meld-assigned URNs and export through Substrait's extension
  mechanism.
- **Scans are logical.** A scan holds a table reference, a projection and pushed-down filters.
  Connector handles, file splits and device buffers are attached by a backend's lowering, never
  written into the dialect.
- **Placement is an op.** A `meld.fragment` groups the relations one backend executes, so the
  partition is visible, serializable, and can be pinned by hand.

Function identity and logical scans are hard to retrofit, so they hold from the start; §1.4 is
additive.

### 1.2 Types

| Type | Meaning |
|---|---|
| `i1`, `i8`–`i64`, `f32`, `f64` | Substrait's `boolean`, integers, `fp32`, `fp64` |
| `!meld.date`, `!meld.timestamp<us>` | Temporal types Meld supports today |
| `!meld.nullable<T>` | `T` or NULL; nullability is part of the type |
| `!meld.relation<T1, …, Tn>` | A relation's output fields, by position |

There is no type for a row. An expression region takes one block argument per field of its input,
so a field reference is a use of argument *i* rather than an operation reading position *i* out of a
row value. MLIR's parser cannot recover an operand's type from its definition, because a forward
reference is legal, so a row-valued operand would have made every field reference spell out its
input's whole schema again.

### 1.3 Operations

Each concept Substrait distinguishes is its own op. No op's meaning depends on which optional
attributes are set.

| Op | Role | Substrait |
|---|---|---|
| `meld.plan { … }` | Declarations and roots | `Plan` |
| `meld.extension_urn @sym "urn"`, `meld.function @sym in @urn "name:signature"` | Declare a function namespace, and a function in it | `SimpleExtensionURN`, `ExtensionFunction` |
| `meld.root names […] { … }` | A root relation and its output names | `PlanRel.root` |
| `meld.named_table […] columns […]` | Logical scan, with optional projection and filter | `ReadRel` |
| `meld.filter %rel { … }` | Rows whose condition yields true | `FilterRel` |
| `meld.project %rel { … }` | The output row; `emit` mappings fold into projects at import | `ProjectRel`, `emit` |
| `meld.aggregate %rel keys { … } measures { … }` | One grouping set | `AggregateRel` |
| `meld.join<kind> %l, %r { … }` | Join with a condition over both inputs' fields | `JoinRel` |
| `meld.sort %rel { … } directions […]` | Sort keys and directions | `SortRel` |
| `meld.fetch %rel offset N count M` | Offset and limit | `FetchRel` |
| a region's block argument *i* | Field reference by position | `FieldReference` |
| `meld.literal …` | Literal, or typed NULL | `Literal` |
| `meld.call @fn(…) options {…}` | Scalar function call | `ScalarFunction` |
| `meld.measure <all\|distinct> @fn(…) options {…}` | Aggregate function call, in `measures` only | `AggregateFunction` |
| `meld.if_then { … } then { … } else { … }` | A condition and a value region per clause, then else; regions keep arms lazy | `IfThen` |
| `meld.cast %x : T to U failure <error\|return_null>` | Cast with failure behaviour | `Cast` |
| `meld.fragment<target> (%inputs) { … }` | Relations one backend executes | `ExtensionSingleRel` / `ExtensionMultiRel` |

### 1.4 Additions when needed

- **Physical joins and aggregation phases.** Hash, merge and nested-loop joins with keys and a
  residual filter; partial and final aggregation.
- **Grouping sets, set operations and windows.**
- **Decimals, strings and nested types.**

## 2. Examples

### 2.1 TPC-H Q6, as imported

The Q6 plan in Meld's Substrait test corpus filters `lineitem` and projects `revenue`. Declarations
keep the plan's URNs and signatures exactly.

```mlir
meld.plan version "0.99" {
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  meld.extension_urn @boolean "extension:io.substrait:functions_boolean"
  meld.extension_urn @arithmetic "extension:io.substrait:functions_arithmetic"
  meld.function @gte_date in @comparison "gte:date_date"
  meld.function @lt_date in @comparison "lt:date_date"
  meld.function @between in @comparison "between:fp64_fp64_fp64"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @and in @boolean "and:bool"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"

  meld.root names ["revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>, !meld.date>

    %selected = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64, %discount: !meld.nullable<f64>,
         %ship: !meld.date):
      %from = meld.literal date "1994-01-01" : !meld.date
      %to = meld.literal date "1995-01-01" : !meld.date
      %after = meld.call @gte_date(%ship, %from) : (!meld.date, !meld.date) -> i1
      %before = meld.call @lt_date(%ship, %to) : (!meld.date, !meld.date) -> i1
      %low = meld.literal 0.05 : f64
      %high = meld.literal 0.07 : f64
      %in_range = meld.call @between(%discount, %low, %high)
          : (!meld.nullable<f64>, f64, f64) -> !meld.nullable<i1>
      %limit = meld.literal 24.0 : f64
      %small = meld.call @lt(%quantity, %limit)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      %keep = meld.call @and(%after, %before, %in_range, %small)
          : (i1, i1, !meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }

    %revenue = meld.project %selected {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64, %discount: !meld.nullable<f64>,
         %ship: !meld.date):
      %product = meld.call @multiply(%price, %discount)
          : (f64, !meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %product : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %revenue : !meld.relation<!meld.nullable<f64>>
  }
}
```

TPC-H's full Q6 sums the product: an aggregate with no keys and one measure.

```mlir
  meld.function @sum in @arithmetic "sum:fp64"

    %total = meld.aggregate %revenue keys {
    ^bb0(%value: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%value: !meld.nullable<f64>):
      %sum = meld.measure all @sum(%value)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
```

### 2.2 The same plan, placed

Placement wraps relations in fragments without changing them. The filter and projection run on the
GPU and the aggregation on the CPU; data crosses between fragments as Arrow buffers (§3.4).

```mlir
  meld.root names ["revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"] columns [...] : !meld.relation<...>

    %revenue = meld.fragment<cuda> (%lineitem) {
    ^bb0(%in: !meld.relation<...>):
      %selected = meld.filter %in { ... }
      %product = meld.project %selected { ... }
      meld.yield %product : !meld.relation<!meld.nullable<f64>>
    } : !meld.relation<!meld.nullable<f64>>

    %total = meld.fragment<cpu> (%revenue) {
    ^bb0(%in: !meld.relation<!meld.nullable<f64>>):
      %sum = meld.aggregate %in keys { ... } measures { ... }
      meld.yield %sum : !meld.relation<!meld.nullable<f64>>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %total : !meld.relation<!meld.nullable<f64>>
  }
```

### 2.3 A cuDF AST, as imported

cuDF-based engines such as Velox's cuDF backend and cudf-polars build `cudf::ast` trees. This
filter mixes classic operations with a JIT operation:

```cpp
cudf::ast::tree tree;
cudf::numeric_scalar<int64_t> three_value(3), two_value(2);
auto& three = tree.push(cudf::ast::literal(three_value));
auto& two = tree.push(cudf::ast::literal(two_value));
auto& a = tree.push(cudf::ast::column_reference(0));
auto& b = tree.push(cudf::ast::column_reference(1));
auto& mod = tree.push(cudf::ast::operation(cudf::ast::ast_operator::PYMOD, a, three));
auto& doubled = cudf::ast::jit::operation(tree, cudf::ast::jit::op::MUL_OVERFLOW, {b, two},
                                          cudf::error_policy::NULLIFY);
auto& same = tree.push(cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, mod, doubled));
```

**Import rules.**

- **Operations** become calls under cuDF namespaces:
  - `urn:meld:cudf:ast` for classic `ast_operator`s;
  - `urn:meld:cudf:row_ir` for `ast::jit::op`s.
- **The two extra arguments of `ast::jit::operation`** become call options, each a list of
  preferences in the order they should be tried, as Substrait's `FunctionOption` is:
  - `error_policy`: whether a fallible operation, such as `MUL_OVERFLOW`, reports an error
    (`PROPAGATE`) or turns the row into NULL (`NULLIFY`);
  - `target_scale`: the decimal scale that `RESCALE`, the only operation that takes one, converts
    to.
- **Column references** map to block argument positions, with `LEFT` and `RIGHT` over the
  concatenated arguments of a join's condition region.
- **Literals** are copied out of their scalars into the IR.

```mlir
  meld.extension_urn @cudf_ast "urn:meld:cudf:ast"
  meld.extension_urn @cudf_row_ir "urn:meld:cudf:row_ir"
  meld.function @pymod in @cudf_ast "PYMOD"
  meld.function @null_equal in @cudf_ast "NULL_EQUAL"
  meld.function @mul_overflow in @cudf_row_ir "MUL_OVERFLOW"

    %kept = meld.filter %input {
    ^bb0(%a: !meld.nullable<i64>, %b: !meld.nullable<i64>):
      %three = meld.literal 3 : i64
      %mod = meld.call @pymod(%a, %three)
          : (!meld.nullable<i64>, i64) -> !meld.nullable<i64>
      %two = meld.literal 2 : i64
      %doubled = meld.call @mul_overflow(%b, %two) options {error_policy = ["NULLIFY"]}
          : (!meld.nullable<i64>, i64) -> !meld.nullable<i64>
      %same = meld.call @null_equal(%mod, %doubled)
          : (!meld.nullable<i64>, !meld.nullable<i64>) -> i1
      meld.yield %same : i1
    }
```

## 3. Running CUDA fragments on cuDF

The cuDF backend lowers a fragment into calls on existing cuDF APIs. Everything in §3.1–§3.4 is
public API; §3.5 uses exported symbols from unshipped headers.

### 3.1 Expressions: cuDF's JIT

Filter and projection regions lower to a `cudf::ast::tree` built with `ast::jit::operation`, which
reaches every row IR opcode and error policy. The tree is then executed with:

- `cudf::compute_table_jit(table, expressions)` for projections;
- `cudf::transform_program`, which compiles once and `run`s per morsel;
- `cudf::filter(table, predicate, table)` for filters.

cuDF compiles these through NVRTC and caches the kernels in memory and on disk.

**Mapping calls to cuDF operations**, for Q6:

| Dialect call | cuDF JIT operation |
|---|---|
| `gte:date_date`, `lt:date_date`, `lt:fp64_fp64` | `GREATER_EQUAL`, `LESS` |
| `between:fp64_fp64_fp64` | `GREATER_EQUAL` and `LESS_EQUAL`, combined with `NULL_LOGICAL_AND` |
| `and:bool` (variadic) | nested `NULL_LOGICAL_AND` |
| `multiply:fp64_fp64` | `MUL` |
| calls under `urn:meld:cudf:*` | the named operation, one-to-one |
| a region's block argument *i* | `column_reference(i)` |
| literals | `ast::literal` over a numeric, timestamp, duration, string or fixed-point scalar |

The lowering from Q6's filter region is then, in outline:

```cpp
cudf::ast::tree t;
auto& ship = t.push(cudf::ast::column_reference(3));
auto& after = cudf::ast::jit::operation(t, op::GREATER_EQUAL, {ship, from_literal});
auto& before = cudf::ast::jit::operation(t, op::LESS, {ship, to_literal});
// ... discount and quantity terms ...
auto& keep = cudf::ast::jit::operation(t, op::NULL_LOGICAL_AND, {after, before});
auto kept = cudf::filter(lineitem, keep, lineitem);
```

### 3.2 Relations: cuDF library calls

| Dialect relation | cuDF call |
|---|---|
| `filter` | `cudf::filter` with the lowered predicate (§3.1) |
| `project` | `cudf::compute_table_jit` (§3.1) |
| `aggregate` with keys | `cudf::groupby::groupby(keys).aggregate(requests)` |
| `aggregate` without keys | `cudf::reduce(column, make_sum_aggregation(), type)` |
| `join` with equality keys | `cudf::hash_join(build).inner_join(probe)` for index pairs, then `cudf::gather`; a residual condition through `cudf::filter_join_indices_jit` |
| `sort` | `cudf::stable_sort_by_key`, a `column_order` and a `null_precedence` per key; stable so that rows the keys leave equal come out in the order they arrived |
| `fetch` | `cudf::slice` |
| `named_table` | the backend's scan: `cudf::io::read_parquet` or tables already on the device |

### 3.3 Fused units beyond elementwise

cuDF's expression JIT fuses only elementwise work. Fusing whole pipelines, such as
`scan → filter → probe → aggregate update`, into one kernel uses **Meld's own hash tables**,
which are planned for optimizations cuDF's tables do not do. The kernels are emitted by Meld (§3.5),
and cuDF's `hash_join` and `groupby` serve as a correctness oracle and a performance baseline.

### 3.4 Fragment boundaries

Fragments exchange Arrow buffers:

- **into cuDF:** `cudf::from_arrow_device`;
- **out of cuDF:** `cudf::to_arrow_device`.

Transfers between differently placed fragments are explicit, which keeps falling back to the CPU
a copy and relaunch.

### 3.5 Meld-emitted kernels through cuDF's cache

For fused units, Meld emits the kernel's CUDA C++, as its NVRTC backend already does, and lets
cuDF compile, link and cache it:

- **Publicly,** `cudf::transform_lto` links a caller-compiled LTO fragment into cuDF's elementwise
  kernel.
- **For kernels of any shape,** `cudf::get_lto_linked_kernel(name, file_fragments,
  memory_fragments)` is exported from libcudf but declared only in an unshipped internal header. It
  links LTO fragments with nvJitLink into a cached kernel.
- **Scalar code** inside those kernels can call cuDF's installed, header-only evaluators
  `row_ir::evaluate<op, policy>`.

The unshipped route has conditions:

- the internal headers, and those of cuDF's librtcx dependency, are vendored from a pinned version;
- the entry point is named `cudf_kernel_entry`;
- RTCX memory fragments (`rtcx::memory_fragment`) are passed without names, so cuDF's cache hashes
  their contents;
- kernels are launched through the CUDA driver API.

Pinning the cuDF version and confining this to one adapter keeps its instability contained. Meld's
own NVRTC backend remains a complete fallback compile route.

### 3.6 Row limit

cuDF's row counts are `int32_t` (`size_type`), so cuDF calls operate on morsels below $2^{31}$ rows.
