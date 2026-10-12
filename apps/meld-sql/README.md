# meld-sql

Runs SQL on Meld.

```console
$ meld-sql --table tpch.lineitem=lineitem.csv -c "
    SELECT sum(l_extendedprice * l_discount) AS revenue
    FROM tpch.lineitem
    WHERE l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24"
revenue: double
----
revenue:
  [
    [
      1718.742
    ]
  ]
```

Meld has no parser, no catalog and no idea what SQL is. It takes a plan in its
own dialect, compiles it, and runs it over Arrow tables. This program is the
part in front of that: it gets a plan out of a query, and hands the plan to
Meld.

## How it works

DuckDB does the SQL. It is a complete, production SQL engine that embeds as a
library, and its Substrait extension will hand back the plan it made instead of
running it. Meld's dialect is a subset of Substrait, so that plan is already
the right shape — importing it is a translation and not a compilation.

So a query goes through five steps, one per source file:

| | |
| --- | --- |
| `lib/Catalog.cpp` | Reads the columns out of each file bound with `--table` and declares them to DuckDB, which is the only catalog in the picture |
| `lib/SqlPlanner.cpp` | Holds the DuckDB session and asks it for `get_substrait_json` of the query |
| `lib/SubstraitTypes.cpp` | Substrait's types and literals, in the JSON encoding protobuf gives them |
| `lib/SubstraitImporter.cpp` | The Substrait plan, as a `meld.plan` |
| `tools/meld-sql.cpp` | The two ends joined: bind, plan, import, then `planInputs` and `runPlan`, which is what `meld-run` does |

Only the C API is used. `duckdb.h` is C, and DuckDB keeps it stable across
versions and compilers, so nothing has to agree with DuckDB about C++ standard
libraries, exceptions, or which compiler built which half. `duckdb.h` is
included by exactly one translation unit and does not appear in any header
here.

`--emit-substrait` prints the plan DuckDB produced, and `--emit-mlir` prints
the plan it was imported as. The second is a plan `meld-run` takes, and one
test runs it there to check that it still is.

## The DuckDB dependency

The build looks for an installed DuckDB first, and downloads DuckDB's own
release build of `libduckdb` if it does not find one — one zip, checksummed,
unpacked into the build directory. There is nothing to compile and no submodule.

| Setting | |
| --- | --- |
| `MELD_SQL_DUCKDB_ROOT` | A directory holding `duckdb.h` and `libduckdb`, used in place of the search |
| `MELD_SQL_DUCKDB_VERSION` | The release to download. Changing it past the pinned version downloads without a checksum, and says so |
| `MELD_SQL_DOWNLOAD_DUCKDB` | Off to require an installed one |
| `MELD_BUILD_APPS` | Off to leave this program, and DuckDB, out of the build entirely |

The Substrait producer is a DuckDB community extension rather than part of
DuckDB, so it is installed on first use and cached under `~/.duckdb`. That
first use needs the network. On a machine without one, fetch
`substrait.duckdb_extension` elsewhere and pass
`--substrait-extension=<path>`; the test suite marks itself unsupported rather
than failing when neither is available.

## Running a query

```
meld-sql [query.sql | -c "<query>"] --table <name>=<path> ...
```

The query comes from a file, from `-c`, or from standard input. Each `--table`
binds a name the query may use to a `.csv` or `.arrow` file; the columns and
their types are read from the file, so there is no schema to write down. A name
may be qualified with a schema, as `tpch.lineitem`, and the schema is created.

The result is printed, or written as Arrow IPC with `-o`. `--target`,
`--jobs`, `--chunk-rows` and the `--gpu-*` options mean what they mean to
`meld-run`, and are passed through to Meld unchanged.

### Columns stored as codes

A `.arrow` file may hold a column as the codes [meld-store](../meld-store)
gave its strings, with the domain they came from recorded in the field's
metadata. Such a column is declared to DuckDB as `VARCHAR`, so the query is
planned over the strings it stands for, and Meld reads and groups the
integers it is. The strings come back at the end, which is the only place
in the query they are needed.

Nothing on the command line says so: the file does, and the strings come
from `meld-store`, which is the storage that wrote them.

Such a column may be compared against a string: `WHERE l_returnflag = 'A'`
runs, and compares codes. The string is looked up in the domain when the
plan is bound to its data, and one the dictionary does not hold is a string
no row equals rather than a query that cannot be asked. Which domain a
constant belongs to is read off the column on the other side of the
comparison, since nothing else in the query says.

`ORDER BY` such a column works, and orders the strings: the answer is
decoded before it is put in order, so what is compared is the text. The
one target that cannot is `cudf`, which orders the rows while they are
still its own columns and still codes.

What is turned down is what a code cannot answer: `<` and `>` between
strings in a predicate, because codes are not ordered the way the strings
they stand for are and there is nothing to decode mid-query, and a
comparison of two columns of different domains, where the same code means
two things.

### `--optimize`

DuckDB's optimizer is off by default, and turning it on will usually produce a
plan that reads nothing. The tables DuckDB is given are declarations with no
rows in them — the rows are in the files, which Meld reads and DuckDB never
sees — and an optimizer that believes a table is empty is right to replace the
scan of it with nothing. The flag is there for looking at what the optimizer
would do, not for running a query faster.

## What doesn't work (yet)

Meld's dialect covers one shape of query, and that shape is what this will
run. A query outside it is turned down and named, never approximated. The
shape is: tables paired with one another, filtered, projected, grouped,
sorted, and cut down to a range of rows.

A pairing is every row of one table against every row of another, and an
inner join is that with the condition as the filter above it, so both run.
Every other join does not: an outer one answers with rows no pairing holds.
The pairing is nested loops, which is the join that always works and never
the fast one, so a join of two large tables will be slow in the way that
implies.

So there are no outer joins, no subqueries, no `UNION`, no `WITH`, no window
functions, and no `ROLLUP`, `CUBE` or `GROUPING SETS`. Within what does run:

* **No string or decimal constants, and no timestamp ones.** `meld.literal`
  carries a typed attribute, and the dialect has one for a date but not for
  those. A timestamp put through as the integer it is stored as would compare
  against the column and quietly mean another instant.

  A string is the exception, and works where it is compared against a
  column stored as codes: `#meld.string` is a string of no domain, and the
  comparison is what says which domain's codes it is to be looked up in.
  Anywhere else it is turned down, because nothing says.

  Date constants do work: `WHERE l_shipdate < DATE '1995-01-01'` runs, which
  is what `test/tpch-q6-dates.sql` is. What does not is date arithmetic, so
  TPC-H Q6 in the spelling its spec template uses — `DATE '1994-01-01' +
  INTERVAL '1' YEAR` — is still turned down, because an interval has neither
  a type nor a literal here. A distribution of the benchmark that has already
  substituted its dates, as DuckDB's own `tpch` extension has, asks for
  neither.
* **`sum`, `count`, `min`, `max` and `avg`**, when combined with
  `DISTINCT` or `FILTER`. Nothing may be computed from an aggregate's
  result either, so `sum(x) / count(*)` and `HAVING` both stop at Meld.
  `SELECT DISTINCT` is fine — it is a grouping, not an aggregate.
* **Some operators and casts are not supported yet:** `IS NULL`, `IN`, `COALESCE`, unary minus, or a cast that
  could lose what it converts, such as `DOUBLE` to `BIGINT`.
* **A bare column named more than once.** `SELECT x AS a, x AS b` is refused,
  because DuckDB's scan reads each distinct column once and writes nothing to
  say it was asked for twice, so the plan produces one column under a root
  naming two. Which name the column answers to is not recoverable from the
  plan either: `x AS a, y AS b, x AS c, y AS d` scans `[x, y]` and names four,
  as consistent with `c` being `x` as with `c` being `y`. Naming a computed
  value twice is fine, since the plan then carries the expression twice —
  `SELECT x + 1 AS a, x + 1 AS b` runs.

Two of these come up more than the rest, and both have the same answer. A
fractional constant is a `DECIMAL` to SQL, not a `DOUBLE`, so arithmetic
between an integer column and one of them produces a decimal, which Meld has
no type for; and an average has to answer in the type of its values, so
`avg` of an integer column is refused too. An explicit
`CAST(<column> AS DOUBLE)` settles both.

Several of these are Meld's limits rather than this program's, and the errors
say which: an error from the importer names what Substrait asked for, and an
error below it came from Meld compiling a plan the importer accepted.

### Queries which need special rejection handling

A plan is the whole of what this program knows about a query, so a query the
producer writes a plan of some *other* query for is the one real danger: there
is nothing left to compare against. Two of those are known, and both are
refused rather than answered.

The first is `FILTER` on an aggregate, which DuckDB leaves out of the plan
instead of declining to write one. The plan that comes back is a correct plan
for the aggregate over every row, and nothing in it is out of place. So the
query is read before it is planned — DuckDB's own parse of it, as JSON — and a
`FILTER` anywhere in it is refused, with the `CASE` that means the same thing
suggested in the error.

The second is a query that reads no column of the table it selects from, as
`SELECT 2 FROM t` does. DuckDB numbers the fields of the project as though the
scan below it produced nothing and then writes a scan of the whole table, so
the project's output mapping is off by the width of the table and picks a
column where the computed value should be. What gives it away is that the
mapping then drops the value the project just computed, which no producer
means, since a project's expressions are pure and one nothing reads is one
nothing needed. The importer refuses that.

Both of these are reported with what went wrong rather than with a wrong
answer, which is the point: a query this refuses costs much less than a query
it answers incorrectly.

## Tests

`ninja check-meld-sql`, which is a suite of its own: `check-meld` is Meld's and
passes whether or not this is built.

A test is the query it runs. lit reads its directives out of SQL's comment
marker, so the file below the comments is the query, and the query is the first
thing a reader sees.
