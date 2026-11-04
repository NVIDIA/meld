# Meld — Compressed Columns

Meld reads columns that are stored compressed and decodes them inside the unit that consumes them,
so a scan over compressed data is one pass over the compressed bytes and nothing is written back
out uncompressed in between. Meld also compiles the encoders that produce such columns. Both come
from MLIR, so both run on a GPU and on a CPU.

The codecs are the lightweight, composable integer ones: bit-packing, frame of reference, delta,
run-length and zigzag, combined into trees such as delta then bit-packing. They are cheap to
decode, and each can decode a chunk of rows on its own, which is what lets decoding fuse into
whatever reads the column.

**Reference implementation.** Simpatico, the compression library in Sirius
(`src/compression/simpatico_codegen`), implements these codecs as a JIT that renders CUDA source
text per compression tree and compiles it with NVRTC. This document takes Simpatico's codec
semantics and buffer layout as the reference, and checks Meld's output against Simpatico's while
Meld's implementation is built (§8).

**Proving ground.** Before decoding fuses into Meld's own units, Meld has to show it compiles these
codecs well, and its interfaces need a real consumer to be shaped against. Sirius provides both:
Meld runs as an alternative to Simpatico's JIT, behind the interface Simpatico's runtime already
calls, with everything else in Sirius unchanged, so the two can be compared on the same data (§9).
Where this document has a choice to make, it makes the one that keeps that comparison direct. What
follows from the comparison is left to its results.

**Status.** Step 1 of Phase 1 (§10.1) is built: the `codec` dialect for bitpack, FOR, zigzag and
raw, `MeldDecoderCompiler`, and Simpatico's backend switch, and so is step 6 (§10.2), lowering
and runtime. The rest is not, and its syntax is illustrative, not a specification; §3.2 shows what is
built beside it.

---

## 1. Scope

**In scope.**

- Decoding bit-packing, frame of reference (FOR), delta, run-length (RLE), zigzag and raw
  (uncompressed passthrough), composed into arbitrary trees, fused into Meld units.
- Encoding the same trees, as units of their own.
- Integer element types of 8 to 128 bits, and the types stored as them: dates, timestamps,
  decimals, dictionary codes. A column may be stored narrower than it is read, each value
  sign-extended from the scheme's integer, and a float may be stored as the integer of its width
  that holds its bits.

**Out of scope, for now.**

- **Block codecs** — LZ4, Snappy, Deflate, ANS and similar general-purpose compressors. They decode
  a whole compressed block at once rather than a value at a time, so they cannot fuse per row. A
  block codec runs as a library call ahead of the unit (`DESIGN.md` §7.5), and what it produces is a
  raw channel of the tree below.
- **Floating-point codecs** such as ALP, and string-specific layouts. Both fit the model of §2 and
  can be added as codecs later.
- **Compressed validity.** A compressed column's validity stays an Arrow bitmap beside its channels
  (§6).

## 2. The model

### 2.1 Chunks

A compressed column is cut into **chunks** of 1024 rows, as in the reference. Every codec restarts
at a chunk boundary: its per-chunk metadata describes that chunk alone, and nothing in one chunk
depends on another. A chunk is therefore the unit of independent decoding, and the last chunk of a
column may be short. Within one tree, every codec is chunked along the same 1024-row tiles of the
column's rows: a bit-packing under a run-length encoding packs, per chunk, the run values of that
chunk's rows.

A compressed column is a **scheme** — the tree of codecs — and its **channels**: the buffers the
encoder wrote, each either one value per chunk (a chunk's minimum, its bit width) or values per row
(packed words, differences, run lengths).

### 2.2 Codecs

| Codec | Channels | Decoded value of row *i* of chunk *c* | Kind |
|---|---|---|---|
| bitpack | `min[c]`, `bits[c]`, `packed`, word offsets per chunk | `min[c]` + the `bits[c]`-wide field *i* of the chunk's packed words; `min[c]` when `bits[c] == 0` | closed form |
| FOR | `reference[c]`, child | child(*i*) + `reference[c]` | closed form if its child is |
| zigzag | child | the inverse zigzag map of child(*i*) | closed form if its child is |
| raw | `values` | `values[i]` | closed form |
| delta | `first[c]`, child (the differences) | `first[c]` + Σ child(0 … *i*−1) | scan |
| RLE | children `values` and `runs`, run offsets per chunk | the value of the run that covers *i* | expand |

### 2.3 Three kinds

What a codec needs in order to produce row *i* decides how it can be generated, and there are three
kinds:

- **Closed form.** Row *i* is a function of the channels and *i* alone. It can be read at any row,
  in any order, by any thread, with no cooperation. A tree of closed-form codecs is a closed-form
  read.
- **Scan.** Row *i* depends on every earlier row of its chunk. The chunk is decoded as a whole, by
  a prefix sum across it. Delta is the one scan codec.
- **Expand.** Where an output row comes from depends on the data. The children are decoded first,
  and the output is placed by a cooperative expansion over the chunk. RLE is the one expand codec.

Two consequences follow. A closed-form column can be read at only the rows an earlier filter kept,
paying nothing for the rows it dropped. A scan or expand column decodes its whole chunk whatever
is kept, and a filter saves only the stores.

## 3. In the IR

### 3.1 Where encoding lives

Compression does not change what a query means, so it does not appear in the plan. The `meld`
dialect stays faithful to Substrait, and a scan stays logical (`CUDF-JIT-DISAGGREGATION.md` §1.1).
Dictionary-encoded strings are different, and they are in the type (`!meld.dict_string`), because
comparing a code with a string literal needs the dictionary.

Compression is a property of the data a plan is run against, the same as its fragments are. The
runtime knows each scanned column's scheme when it binds inputs, and the lowering is told it: the
scheme of every compressed input column becomes part of what the unit is compiled from. Since the
generated code differs per scheme, the unit's text differs, and Meld's compiled-code cache, keyed
on that text, keeps the variants apart with no further work.

As built, the schemes sit beside the plan, and a scan names each encoded column's scheme in a
`codec.schemes` attribute:

```mlir
%lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_quantity", "l_extendedprice"]
    {codec.schemes = {l_quantity = @quantity}}
    : !meld.relation<i32, f64>
```

### 3.2 The `codec` dialect

A scheme is written once, in the direction data flows when encoding. Its decoder and its encoder
are both lowered from that one description, so the two cannot disagree about a layout:

```mlir
// l_orderkey: delta, then bit-packing of the differences.
codec.scheme @orderkey : i64 chunk 1024 {
^bb0(%input: !codec.strided<i64>):
  %first, %diffs = codec.delta %input
      : !codec.strided<i64> -> (!codec.per_chunk<i64>, !codec.strided<i64>)
  %min, %bits, %packed = codec.bitpack %diffs
      : !codec.strided<i64> -> (!codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words)
  codec.channels "first" %first, "min" %min, "bits" %bits, "packed" %packed
}
```

- `!codec.strided<T>` is a value per row, at a fixed stride; `!codec.per_chunk<T>` a value per
  chunk; `!codec.words` packed 32-bit words with an offset per chunk.
- Each codec op's results are its outputs. A result that is not consumed by another codec is a
  channel, and `codec.channels` names it.
- The chunk size is part of the scheme, so it is a compile-time constant of every unit that reads
  the column.
- RLE has two per-row results, `values` and `runs`, each of which may be compressed further.

As built, for the closed forms, a codec op carries its node number, which is Simpatico's, and its
result types follow from its input's; a channel's name is its codec's name for that result, so
`codec.channels` lists values only:

```mlir
codec.scheme @quantity : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %zigzag = codec.zigzag %deltas node 1 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %zigzag node 2 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}
```

`codec.raw` has one result, `!codec.compact<T>`: values read at an offset per chunk, which is a
parameter of its own, as the words' offsets are.

### 3.3 Decoding inside a unit

A unit reads row *i* of a plain column through `ColumnAccess::loadField`, which assumes Arrow's
values buffer. A compressed column is read through its scheme instead, and what that emits depends
on the kind of the tree (§2.3):

- **A closed-form tree** becomes an inline read at the row: load the chunk's metadata, extract the
  field, apply the transforms above it. This works under the `linear` schedule Meld has today, with
  one lane per row on a GPU and a plain loop on a CPU. No cooperation is needed.
- **A tree containing a scan or an expand** needs the `tiled` schedule (`DESIGN.md` §6.3), with tiles
  aligned to chunks. The tile decodes its chunk cooperatively into tile-local scratch, and the fused
  body of the unit then runs over the tile's rows, reading decoded values from there.

The first is built, on `codec::ChunkReader`, which the decoders of §9 use too.

### 3.4 Where to materialize

A pass over the decoder decides which intermediate results go to tile-local scratch (shared memory
on a GPU, a stack array on a CPU) and which stay inline:

- the children of an expand are always materialized, since the expansion reads them at positions
  it computes;
- a scan's input stays inline when it is closed form: its read goes straight into the prefix sum
  with no buffer in between;
- a scan whose input is itself a scan or an expand reads that input from scratch;
- scratch is reused between siblings, and the peak is part of the unit's launch shape.

### 3.5 Selections and skipping

Once decoding is inside the unit, a filter on a compressed column is an ordinary filter. Two things
make it cheaper than filtering decoded data:

- **Late reading.** A closed-form column referenced only after a filter is read only for the rows
  the filter kept.
- **Chunk skipping.** Bit-packing bounds a chunk's values to `[min, min + 2^bits − 1]`, so a range
  predicate can discard a whole chunk from its metadata without reading a packed word. This is a
  zone map that comes for free with the encoding.

A unit may also be handed a selection made by an earlier unit, as a bitmap or as sorted row
indices grouped by chunk, and iterate only the chunks and rows it touches. That extension of the
unit ABI is not specific to compression, but compressed inputs are where it pays most, because
skipping a chunk skips decoding it.

## 4. What the tiled schedule must provide

Scan and expand codecs need the following of the tiled schedule, on both targets:

| Primitive | GPU | CPU |
|---|---|---|
| Tile-local scratch | shared memory, sized per unit | a stack array |
| Barrier | `nvvm.barrier0` | nothing: one thread owns a tile |
| Tile scan (sum, exclusive and inclusive) | cooperative block scan | a sequential loop over the tile |
| Tile reduce (min, max, or) | cooperative block reduce | a sequential loop |
| Ballot and population count | warp vote and `popc` | bit operations over the tile |

On a GPU the cooperative primitives come from CUB, through `extern "C"` wrappers instantiated ahead
of time for each element type, operator and tile shape a unit can ask for. Each wrapper also exports
the size and alignment of its temporary storage, which the unit reserves in shared memory. How the
wrappers reach a unit matters:

- **Linked by the driver**, as relocatable PTX the way the group and join tables are today. Simple,
  but a call across modules is never inlined: a thread's items cross it through local memory, and a
  closed-form read cannot fold into the scan's input load.
- **Linked as LLVM bitcode** into the unit's module before NVPTX code generation, with the wrappers
  compiled by clang. The primitive inlines into the loop. This needs a clang matching Meld's LLVM,
  and one that supports the CUDA toolkit in use.

The second is the target; the first is a way to start. CUB is device-only, so the CPU versions are
Meld's own sequential loops over a tile. Working in Sirius (§9) needs only the GPU versions.

Tiles are aligned to chunks, inside a fragment: a fragment's rows need not be a multiple of the
chunk size, and its last tile is short. The global tile space of `DESIGN.md` §6.5 counts chunks per
fragment.

## 5. Encoding

An encoder is a unit of its own. It reads a flat column and writes the scheme's channels. Per chunk
it reduces (minimum and maximum, hence bit width; a reference per chunk), scans (run counts,
positions of packed words) and writes. Encoders use the same tile primitives as decoders.

Packed output is written over-allocated: each chunk gets room for its worst case, so a chunk can
write without knowing the sizes of the chunks before it. A compaction after the unit closes the gaps,
using a prefix sum of per-chunk sizes. This is the reference's approach and keeps the encoder a single
launch.

An encoder rarely fuses with a query, but one that writes a query's result compressed fuses with the
projection that produces it.

Choosing a scheme for a column means trying many of them, encoding and decoding each candidate.
That search is an offline tool, run once per dataset to pick the schemes that are then stored; a
query reads columns whose schemes are already fixed. Its compile cost is a tooling concern, not a
query one (§7).

## 6. Buffers and the ABI

A column in `ExecutionUnitABI.h` contributes two pointers: values and validity. A compressed column
keeps that pair, with an unused values pointer and Arrow's validity bitmap. Its channels follow the
last column's pair, in column order, each in the scheme's order (`codec::channelBuffersOf`), so no
column's pair moves. A fragment of a compressed column starts at a chunk boundary.

The runtime binds tables as `BoundTable`s (`BoundTable.h`) rather than Arrow tables. A column is
a field, which holds the decoded type, and chunks of buffers. Each buffer is a pointer, a size, a
residence (host or device) and an owner that keeps it alive. A compressed column also names its
scheme and chunk size, and each of its chunks holds the scheme's channels. `makeEncodedColumn`
binds channels the caller already has, and `encodeColumn` runs Meld's encoder
(`EncodedColumn.h`). An Arrow table converts to and from a `BoundTable` when no column is
compressed or on the device. Before compiling, `runPlan` adds each bound scheme to the module and
names it in the scan's `codec.schemes`. The fragment cache rebases a fragment by slicing its
channels at its first chunk. A fragment of a column on the device is sliced in place, and is cut
on a byte of its validity, so the bitmap needs no copy.

Some metadata is derived when a column is loaded rather than stored. The reference stores each
chunk's count of packed words and computes word offsets from them with a prefix sum on the device.
Meld's fragment cache is keyed on the buffers a fragment was read from, so a derived channel is
computed once per loaded column and kept with it.

## 7. Caching and compile latency

The scheme is in the unit's text, and literals are already outside it (`Execution/LiteralBuffer.h`).
Two queries over the same schemes that differ only in their values share compiled code. A predicate
constant tested against a compressed column is a literal like any other.

Meld's compiled-code cache is per process. Scheme search, and any engine that restarts often, also
needs a persistent cache, keyed on the unit's text and on the environment it was compiled for
(compiler and LLVM versions, target architecture). The reference keeps one, with its identity
format in `simpatico_codegen/CACHE_FORMAT.md`.

Compiling through MLIR and LLVM's NVPTX backend skips the step that dominates the reference's
compile time: NVRTC parsing generated CUDA C++ together with the CUB headers it includes, and
instantiating their templates. Both routes still pay for assembling PTX into machine code. Compile
times are recorded against the reference all the same, so the difference is a number rather than an
expectation.

## 8. The reference: Simpatico

### 8.1 What is taken

- **Codec semantics and buffer layout**, exactly: chunk size, the bit order of packed words, how
  delta and RLE lay out their per-chunk data, and the per-node channel names. A compressed column
  the reference encoded is a valid Meld input. This lets the two be compared buffer for buffer, and
  lets existing compressed data be read.
- **Its tests and plans**, such as the per-column schemes chosen for TPC-H at scale factor 1000.
- **Round trips in both directions** as the correctness check: reference encode then Meld decode,
  and Meld encode then reference decode, both bit-identical to the input.

### 8.2 How its parts map

| Simpatico | Meld |
|---|---|
| A runtime `FusedTree` of codecs | A `codec.scheme` |
| Encode and decode renderers, emitting CUDA source | Two lowerings of the scheme |
| Inline transforms versus a stage boundary in shared memory | Codec kinds (§2.3) and the materialization pass (§3.4) |
| Decode kernel shapes: which rows are enumerated | Selection inputs to a unit (§3.5) |
| Decode kernel shapes: what is done per row (store, range ballot, dictionary gather, string offsets) | Whatever the unit fuses after the read |
| Predicate constants as kernel parameters | The literal buffer |
| NVRTC, its kernel cache and disk cache | Meld's compile pipeline, and a persistent cache (§7) |
| CUB block scan and reduce, included as source | CUB through precompiled wrappers on a GPU, Meld's loops on a CPU (§4) |
| Host bridge synthesizing word offsets and compacting encoder output | Derived channels in the fragment cache (§6), and the encoder's compaction (§5) |

The second and third rows are the main difference. Simpatico renders one kernel per scheme and
kernel shape, from a list of shapes someone has written. In Meld, decoding is a way of reading a
column, so it fuses with whatever the unit does next.

## 9. Proving ground: Sirius, alongside Simpatico's JIT

### 9.1 The seam

Sirius calls Simpatico through a cuDF-level API: `compress_with_plan` takes a `cudf::table_view` and
a scheme per column, and the `decompress` family returns cuDF columns, whole or for a selection.
Beneath that API, every JIT kernel goes through the same three steps in Simpatico's runtime
(`bridge/codegen_runtime.cpp`), once for decoding and once for encoding:

1. **Render**: `render(tree, element_type, num_chunks, shape)` produces CUDA source, the kernel's
   entry symbol, the order of its parameters, and its launch geometry.
2. **Compile**: `KernelCache::get_or_compile_plain` compiles the source with NVRTC, or finds it in
   the in-process or disk cache.
3. **Launch**: `cuLaunchKernel`, binding each channel's device pointer by its node and field name
   in the order the render reported, then the output and row count, then the shape's trailing
   parameters.

Meld offers an alternative for the first two steps, and touches nothing else. The tree, the stored
format, the buffers and their allocation, the block codecs, validity, the selection layouts, the
cuDF columns Sirius gets back and late materialization all stay in Simpatico, unchanged. That keeps
any difference between the two backends down to the kernels themselves.

### 9.2 What Meld provides

A library, `MeldDecoderCompiler`, that depends on MLIR and LLVM and on nothing else of Meld: not
Arrow, not the execution runtime. Configuring Meld with `MELD_CODEC_ONLY` builds that library
alone, which is how Simpatico builds it, from Meld's sources, as part of its own build. This
interface is a first draft, and refining it against what Sirius actually needs is part of the
point. As built (`include/meld/Codec/DecoderCompiler.h`):

```cpp
namespace meld::codec {
struct KernelImage {
  std::string ptx;                    // linked by the driver into a cubin
  std::string entry;
  std::vector<KernelParameter> params; // in launch order: channels by (node, field), output,
                                       // row count, then the shape's trailing parameters
  int blockThreads;
  int sharedBytes;
  int chunksPerBlock;
};
std::optional<KernelImage> compileDecoder(std::string_view scheme, DecodeShape, int smArch,
                                          std::string *diagnostics = nullptr);
std::optional<KernelImage> describeDecoder(std::string_view scheme, DecodeShape,
                                           std::string *diagnostics = nullptr);
std::string_view compilerIdentity();
}
```

- The element type is the scheme's, so it is not a parameter of its own. A scheme Meld cannot
  decode, or that does not parse, gives nothing, and says why in `diagnostics`.
- `describeDecoder` is everything but the PTX, without compiling: what an engine that keeps
  kernels of its own needs to launch one it already has.
- `compilerIdentity` names what Meld's code depends on: its version, a SHA-256 of the sources that
  generate decoders, and its LLVM.
- `DecodeShape` is a struct of the two choices below, of which only the plain one, every row
  stored, is compiled so far. `compileEncoder` is not built yet.

- `scheme` is the text of a `codec.scheme`. A small adapter on Simpatico's side builds it from a
  `FusedTree`, keeping the reference's node numbering so channel names line up.
- `DecodeShape` names the same points as the reference's: which rows are visited (all of a chunk,
  those set in a selection mask, a sorted list of row indices, the chunks of a chunk-bucketed row
  set) and what is done with each (store it, test it against a range into mask words, gather its
  dictionary key's bytes, emit its string offset and length). Here they are a list, as in the
  reference; once decoding is inside units (§3) they become ordinary fusion.

### 9.3 Choices that working alongside Simpatico fixes

- **Layout.** Bit-identical to the reference, on every channel, in both directions.
- **Chunk size** 1024, everywhere: Simpatico's selection masks (32 words per chunk), its row sets
  (16-bit positions within a chunk) and Sirius's late materialization (row ids split by 1024) all
  assume it.
- **Kernel ABI.** Simpatico's, not Meld's unit ABI. Literals such as range bounds stay kernel
  parameters, so one compiled kernel serves every value.
- **No Arrow boundary.** Simpatico allocates every buffer, through RMM; a Meld kernel only reads
  and writes device pointers it is handed.
- **Targets.** GPU only. The CPU versions of §4 wait for decoding inside units.
- **Caching.** Meld's output is cached in Simpatico's caches, under an identity of its own, so
  Sirius's cache directory and its pruning go on working: the request is the scheme's text (which
  holds the element type), the entry (which follows from the shape) and the target architecture;
  the environment is `compilerIdentity()` and the driver's version, since the driver's linker makes
  the cubin. A kernel found on disk is launched without compiling, from `describeDecoder`.

### 9.4 Selecting a backend, and measuring

Simpatico chooses the backend per process: `nvrtc`, as today, `meld`, or `shadow`, which runs both,
compares their outputs and reports the first difference. Shadow mode checks correctness on real data
rather than on tests alone. Sirius builds with Meld only behind a CMake option that is off by
default, which brings LLVM and MLIR into its environment only when it is on.

The comparison records:

- **Correctness.** Whether Simpatico's own test suite and Sirius's compression tests
  (`sirius_unittest "[compression]"`) pass with `meld`, and whether `shadow` reports anything across
  TPC-H at scale factor 1000, compressed and pinned, under the query suite.
- **Decode throughput** per column, on the same GPU. The schemes in Simpatico's
  `plans/tpch_sf1000/` record the reference's throughput for each column, which is the baseline.
- **Encode throughput**, the same way.
- **Compile time** per kernel, cold, against NVRTC with its disk cache off.
- **End to end**, TPC-H in Sirius over compressed tables, under each backend.

### 9.5 Beyond decoding: running units in Sirius

Decoding is the first seam. The second is the one that lets fusion go past what Sirius does
today. Sirius hands Meld tables that are already on the device.

A `BoundTable` whose buffers are on the GPU, plain or compressed, is read where it is. A host
buffer is copied once and cached on the card. `tableToDevice` (`DeviceAnswer.h`) puts a table there
with memory from a `DeviceAllocator`, which may be an RMM one.

How answers go back is left until the integration shows what Sirius's operators want from a batch.
Answers come back to the host for now.

## 10. Sequence

### 10.1 Phase 1: alongside Simpatico

1. **Closed-form decoding.**
   - **Do:** `MeldDecoderCompiler`, the `codec` dialect, full decoding of bitpack, FOR, zigzag and
     raw; the adapter and the backend switch in Simpatico.
   - **Exit:** columns of those schemes decode bit-identically under `shadow`.
   - **Done.** Simpatico's suite passes under `meld` and under `shadow` (but for two tests that do
     not depend on the backend: one fails the same way under `nvrtc`, the other forbids the
     synchronization `shadow` needs).
     `test_meld_decode` decodes every closed-form tree of up to two transforms, in all five
     widths, over full-range and extreme values as well as small ones, with both compilers, bit
     for bit. A Meld compile takes about 10 ms and the driver's link of its PTX under 2 ms.
2. **Scan and expand.**
   - **Do:** the GPU tile primitives (§4), delta, RLE and materialization (§3.4).
   - **Exit:** every scheme in `plans/tpch_sf1000/` decodes bit-identically, including RLE whose
     values are delta of an RLE, with every leaf bit-packed.
3. **The remaining decode shapes.**
   - **Exit:** every shape the reference ships, so that every decode path Sirius takes (full, scan
     filter, compacted against a mask, a chunk-bucketed row set) runs on Meld.
4. **Encoding.**
   - **Exit:** `compress_with_plan` through Meld writes bit-identical channels.
5. **Measurement.**
   - **Exit:** the measurements of §9.4 are recorded, and the interface of §9.2 is revised by what
     was learned.

### 10.2 Phase 2: decoding inside units

6. **Closed-form decoding in units.**
   - **Do:** compressed columns in the unit ABI (§6), read inline under the `linear` schedule.
   - **Exit:** TPC-H Q6 over a bit-packed `lineitem` agrees with the uncompressed run on CPU and GPU.
   - **Done**, on both targets, with an integer Q6 (`test/Execution/encoded-tpch-q6.mlir`).
     `meld-run --encode` encodes a column on the host. A join's build key cannot be encoded yet.
7. **The tiled schedule on both targets**, with delta and RLE inside units.
   - **Exit:** delta-then-bitpack columns such as `l_orderkey` decode inside a fused unit, on both.
8. **Skipping and selection** (§3.5).
   - **Exit:** a selective scan over compressed data reads fewer bytes than the uncompressed scan,
     measured.
9. **Meld's own persistent cache** (§7), for use outside Sirius.

## 11. Open questions

- How a compressed column is stored and read back beyond `apps/meld-colstore`, which keeps a
  `BoundTable`'s buffers in files with a JSON manifest. No valid Arrow layout holds channels
  cheaply, because a struct's children are as long as its rows.
- Whether Meld's format stays bit-identical to the reference beyond the comparison, or may change,
  for example to record a chunk size per scheme. Simpatico's selection layouts and Sirius's late
  materialization would then have to take it as a parameter.
- **For phase 2**, strings: offsets compressed as delta then bitpack, and dictionary codes as
  bitpack under `!meld.dict_string`, read without materializing either.
- **For phase 2**, whether block codecs run as a separate step or fuse into the start of a unit,
  decompressing a block into tile-local scratch.
