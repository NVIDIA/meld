# meld-velox

Meld under Velox, and so under Presto: a Velox driver adapter that hands a
partial aggregation, with the filters and projections that feed it, to
Meld, and leaves everything else where Velox put it.

```
TableScan ─▶ FilterProject ─▶ PartialAggregation ─▶ PartitionedOutput
TableScan ─▶ Meld ─────────────────────────────────▶ PartitionedOutput
```

## Library layout and symbol isolation

Velox links an Arrow C++ of its own, and so does Meld, and they are not the
same version. Arrow C++ does not version its symbols, so two of them in one
process are told apart by nothing but where they are looked up, and the
wrong lookup is a crash in a stranger's code rather than a link error.

So Meld is never linked into Velox. It is loaded beside it:

* **`libmeld-velox.so`** is built here, by Meld's build. It is all of Meld
  and has a C interface, [MeldVelox.h](include/meldvelox/MeldVelox.h): a
  plan goes in as the text of a `meld.plan`, and rows go in and come back
  as the structs of the Arrow C data interface, which are the same layout
  whichever Arrow wrote them.
* **[velox/](velox)** is built by Presto, against Presto's Velox. It
  includes that one C header and links nothing of Meld's.

Velox loads the library with `RTLD_LOCAL`, so nothing it defines is in the
scope Velox's own references are looked up in. That keeps the library out
of Velox, and not Velox out of the library: what the library needs is
looked up in the process's scope first. `presto_server` is linked with
`-export-dynamic`, for the plugins it loads, and so exports its Arrow C++,
of another version than Meld's. So the library keeps its Arrow to itself:

* Meld built with `-DMELD_ARROW_STATIC=ON` links Arrow's archives rather
  than its shared libraries, and the library hides what it links from them.
  There is nothing of Arrow left for it to look up.
* The library is linked `-Bsymbolic`, so that what it does define binds to
  itself: Arrow's inline functions and templates are compiled into Meld's
  own objects, and `presto_server` exports the same names.
* Velox reads which shared libraries the library needs before loading it,
  and refuses to load one that needs a shared Arrow into a process that
  exports Arrow C++ symbols.

The library does export everything else it has. Meld's MLIR is both the
archives it names and `libMLIR.so`, and there has to be one copy of what
the two share: libMLIR.so binds to the library's, as it binds to a Meld
executable's. Hiding them gave libMLIR.so its own copy, and the first
location it made belonged to the wrong one.

## Velox integration

The adapter looks for a partial aggregation and walks back from it over the
filters and projections feeding it, then writes them as one plan
([MeldPlanWriter](velox/MeldPlanWriter.cpp)) and asks Meld whether it can
run it, which compiles it. Meld also says what the plan answers with, and
the adapter compares that with what Velox expects, since the type an
aggregate answers in is Meld's to choose. Any refusal leaves the driver as
it was, and says why under `--v=1`.

Only aggregations in Velox's partial step (`AggregationNode::Step::kPartial`)
are replaced; intermediate, final and single-step aggregations stay in
Velox. Meld executes a plan over a complete table rather than over a stream
of batches, so the operator buffers `meld.rows-per-run` rows, runs the plan
over them, emits the result and repeats. This is correct only for a partial
aggregation: its output is merged by a downstream final aggregation, which
accepts any number of partial rows per group. A final or single-step
aggregation must see all of its input before producing output, which would
mean buffering the entire input.

Currently translated:

| | |
| --- | --- |
| Types | `BOOLEAN`, `TINYINT` to `BIGINT`, `REAL`, `DOUBLE`, `DATE`, every one of them possibly NULL |
| Expressions | columns, literals, `CAST` and `TRY_CAST`, comparisons, `BETWEEN`, `AND`, `OR`, `NOT`, and `+ - * /` |
| Aggregates | `sum`, `count`, `min`, `max`, with no mask, no `DISTINCT` and no ordering, over one grouping set |

Strings are refused because Meld compares only dictionary codes, and a
Velox string column is not one.

A plan is written in terms of what it computes and never of what Velox
called things: the columns are named after their places, as are the
functions it declares. Every driver of a pipeline therefore writes the same
text, and Meld compiles it once.

## Building and configuration

A Meld for Presto is a build of its own, with Arrow's archives. Without
CUDA, its library needs neither the CUDA driver nor cuDF; with it, the
library can run on a GPU as well:

```console
$ cmake -S . -B build-cpu -G Ninja -DMELD_ENABLE_CUDA=OFF -DMELD_ARROW_STATIC=ON
$ cmake -S . -B build-gpu -G Ninja -DMELD_ARROW_STATIC=ON
$ ninja -C build-cpu MeldVelox
```

`meld-server` is left out of either build, since Flight SQL comes only as
a shared library and would bring a shared Arrow with it.

In the worker's `config.properties`:

```properties
meld.enabled=true
meld.library-path=/data/asuhan/meld/build-cpu/apps/meld-velox/libmeld-velox.so
# Optional.
meld.rows-per-run=1048576
meld.threads=1
meld.target=cpu
```

`meld.target` is `cpu`, `gpu` for Meld's own code compiled to PTX, or
`cudf` for cuDF's kernels. The last two need a library built with CUDA,
and a plan the target cannot run is refused when the adapter asks, as any
other is: today cuDF is not asked for a grouped aggregation, so on `cudf`
only the aggregations without keys go to Meld. A run on a GPU copies the
rows it gathered to the card and its answer back, every
`meld.rows-per-run` rows.

Presto is built with `-DPRESTO_ENABLE_MELD=ON
-DPRESTO_MELD_SOURCE_DIR=<this directory>`. [presto/](presto) is the change
to Presto that reads those two: a CMake option, a subdirectory, and a call
beside cuDF's at startup.

The coordinator is Presto's own, configured for native workers. For the
`tpch` catalog, it has to name columns as the worker's connector does:

```properties
connector.name=tpch
tpch.column-naming=STANDARD
```

`--vmodule=MeldDriverAdapter=1` on the worker says, for every driver, which
aggregation Meld runs and why it does not run the others.

## Limitations

* **Meld ending the process ends the worker.** Meld treats corrupt input
  and its own bugs as fatal, which is right for Meld and hard on a server
  running other people's queries beside the one that tripped it.
* **What Arrow's archives need, the library needs shared.** Its
  compression libraries, re2 and mimalloc are looked up in the process
  when the library is loaded. They are C libraries or the same ones
  `presto_server` links, except LZ4, of which `presto_server` exports a
  copy of its own; LZ4 keeps its interface from one version to the next.
* **Dictionary and constant columns are copied on the way in.** Meld reads
  plain columns, so dictionary-encoded and constant vectors are expanded into
  flat buffers when they are exported. Flat columns are passed without a
  copy, and lazy columns are loaded first.
* **Integer arithmetic wraps on overflow.** Presto fails a query on an
  integer overflow or a division by zero, and Meld does not.

## Testing

```console
$ ninja check-meld-velox
```

`meld-velox-run` stands in for Velox: it loads the library and calls
nothing but its C interface, and it links none of Meld, MLIR or LLVM,
because a library that only worked where those were already loaded would
pass here and fail in Presto. It runs plans from Meld's own tests and
checks for the answers they do, and one plan in exactly the shape the
Velox half writes.
