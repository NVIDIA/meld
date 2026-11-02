# Applications

Programs and extensions that are built on Meld rather than part of it.

Meld is a library: a dialect, a compiler for it, and a runtime that executes
what the compiler produced over Arrow tables. It has no opinion about where a
plan comes from. Most of the things in this directory are the other half of
that sentence — each one decides where its plans come from, and then calls
Meld. The others extend Meld from outside, through its public interfaces.

Rules:

* An application depends on Meld's public headers and libraries, and on
  nothing in `lib/`. If an application needs something Meld does not export,
  the fix is to export it, not to reach past the header.
* Meld does not depend on an application. Nothing under `include/`, `lib/` or
  `tools/` names anything here, and the only mention of this directory in
  Meld's build is the `add_subdirectory` at the bottom of the top-level
  `CMakeLists.txt`, behind `MELD_BUILD_APPS`.
* An application brings its own dependencies and its own tests. Configuring
  with `-DMELD_BUILD_APPS=OFF` leaves a build that neither looks for them nor
  needs them, and deleting this directory leaves Meld building and passing
  `check-meld`.

## What is here

| Application | What it does |
| --- | --- |
| [meld-colstore](./meld-colstore) | Keeps tables on disk as Meld binds them, with columns encoded by a `codec.scheme` and read back without being decoded |
| [meld-group-range](./meld-group-range) | An example group table written outside Meld, which addresses a dense key range directly instead of hashing |
| [meld-sql](./meld-sql) | Runs SQL on Meld, by planning the query with DuckDB and importing the Substrait plan that comes out |
| [meld-server](./meld-server) | Serves SQL on Meld over Arrow Flight SQL, by putting a socket in front of what `meld-sql` does |
| [meld-store](./meld-store) | Holds the strings a dictionary-encoded column's codes stand for, and answers Meld's `Dictionary` with them |
| [meld-velox](./meld-velox) | Runs Velox's partial aggregations on Meld, and so Presto's, behind a driver adapter that loads Meld rather than links it |
