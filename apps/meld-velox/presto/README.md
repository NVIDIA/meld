# The change to Presto

[presto-meld.patch](presto-meld.patch), against prestodb/presto at
`91479c2659`. From the root of a checkout:

```console
$ git apply /path/to/meld/apps/meld-velox/presto/presto-meld.patch
```

It adds `PRESTO_ENABLE_MELD` and `PRESTO_MELD_SOURCE_DIR`, builds
[../velox](../velox) into `presto_server_lib` when the first is on, and
registers the adapter at startup, beside cuDF, when the worker's
`config.properties` says `meld.enabled=true`.
