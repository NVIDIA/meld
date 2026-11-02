# meld-colstore

Tables kept on disk as Meld binds them. A store is a directory per table:

- `manifest.json`: the table's name and rows, and for each column its name, type, nullability,
  field metadata, NULL count and file. An encoded column also has its `codec.scheme` text and where
  each of its channels is.
- `column<N>.bin`: the column's buffers. Each starts on a 64-byte boundary: the values (or the
  channels, in `codec::channelBuffersOf` order), then the validity if any row is NULL.

`readStore` maps the files into memory and returns a `BoundTable` over the mappings. An encoded
column is bound through `makeEncodedColumn`, so a channel too short for its rows, or a scheme that
does not encode the column's type, is turned away there. Nothing is decoded: the plan reads the
channels as they are stored.

```bash
build/bin/meld-colstore write test/Execution/encoded-tpch-q6.mlir --store /tmp/store \
  --table tpch.lineitem=lineitem.csv \
  --codec-schemes test/Execution/Inputs/lineitem-schemes.mlir \
  --encode tpch.lineitem.l_quantity=quantity
build/bin/meld-colstore run test/Execution/encoded-tpch-q6.mlir --store /tmp/store --target gpu
```

`write` reads the columns the plan reads, at the types it reads them as. `run --device-inputs`
copies the stored tables to the GPU first.

The suite is `check-meld-colstore`.
