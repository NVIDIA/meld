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
scope Velox's own references are looked up in. It refuses to load it at all
if the process already exports an Arrow C++ symbol, since the library's
Arrow would then bind to it.

The library does export everything it has. Meld's MLIR is both the archives
it names and `libMLIR.so`, and there has to be one copy of what the two
share: libMLIR.so binds to the library's, as it binds to a Meld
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

In the worker's `config.properties`:

```properties
meld.enabled=true
meld.library-path=/data/asuhan/meld/build/apps/meld-velox/libmeld-velox.so
# Optional.
meld.rows-per-run=1048576
meld.threads=1
```

Presto is built with `-DPRESTO_ENABLE_MELD=ON
-DPRESTO_MELD_SOURCE_DIR=<this directory>`. [presto/](presto) is the change
to Presto that reads those two: a CMake option, a subdirectory, and a call
beside cuDF's at startup.

## Limitations

* **Meld ending the process ends the worker.** Meld treats corrupt input
  and its own bugs as fatal, which is right for Meld and hard on a server
  running other people's queries beside the one that tripped it.
* **This build of Meld brings cuDF with it.** It was configured with cuDF
  and CUDA on, so the library needs libcudf to load even though it only
  ever runs on the CPU here. A build of Meld without them makes a library
  without them.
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
