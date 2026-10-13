# meld-server

Serves SQL on Meld, over Arrow Flight SQL.

```console
$ meld-server --table tpch.lineitem=lineitem.csv &
meld-server: listening on 127.0.0.1:31337
meld-server: serving tpch.lineitem=lineitem.csv
```

A client sends a query and reads back Arrow:

```python
import adbc_driver_flightsql.dbapi
with adbc_driver_flightsql.dbapi.connect("grpc://127.0.0.1:31337") as db:
    print(db.cursor().execute("""
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM tpch.lineitem
        WHERE l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24
    """).fetch_arrow_table())
```

## Why Flight SQL

Meld answers with an `arrow::Table`, and Flight SQL's wire format is Arrow
IPC. So the answer is not converted on the way out — it is put on the wire
as the buffers it already was. A row-oriented protocol would have meant
writing an encoder with a type catalog of its own, which is a great deal of
code that would only ever make Meld's answers worse.

Flight SQL also carries Substrait natively, which is Meld's own input
language. That door is not open yet — see below — but it is the reason
this protocol and not another.

## What it does

Two endpoints, which are the two a query needs:

| | |
| --- | --- |
| `GetFlightInfoStatement` | Plans the query and says what the answer will look like, without running it |
| `DoGetStatement` | Runs it and streams the answer |

Everything else is `FlightSqlServerBase`'s, which is to say unimplemented.
No prepared statements, no transactions, no catalog browsing, no
`SqlInfo`. A client that needs one of those is turned down rather than
answered, and that is deliberate: this is the smallest thing that sends a
query and gets a result.

**It follows that JDBC and ODBC drivers will not connect.** They ask for
`SqlInfo` and the metadata endpoints when they open a connection. ADBC and
a plain `FlightSqlClient` go straight to the query and work.

## How a query is served

Everything in front of Meld is [meld-sql](../meld-sql)'s, unchanged: the
catalog is the files bound with `--table`, DuckDB plans the query, and the
Substrait plan it answers with is imported as a `meld.plan`. From there it
is what `meld-run` does. The protocol is the only new thing.

Nothing is remembered between the two calls. A Flight ticket carries the
query it came from, so `DoGetStatement` plans again rather than finding an
answer put aside for it. That means no session, nothing to expire, and no
answer held in memory between two round trips, at the cost of planning
twice — microseconds, against a query that is milliseconds and up.

### The schema, before there is an answer

`GetFlightInfo` has to describe the answer before any of it exists, and a
plan is enough to do it: it states the type of every column it answers
with, so `toArrowSchema` of the root gives the schema and nothing runs.

One thing has to be undone there. A column held as a dictionary's codes
travels through Meld as integers and is answered as the strings they stand
for, because `runPlan` decodes before the answer leaves. So the schema
reported here says `utf8` where the plan says a domain's codes. Getting
that wrong would be a client told one thing in the `FlightInfo` and sent
another in the batches, which is why the test checks the two against each
other rather than against a written-down schema.

## What a client is told when a query cannot run

A query arrives from somewhere that is not the operator, so a query nobody
can run is a request to turn down: the reason goes back down the wire as a
gRPC error, and the service goes on serving. Meld reports what it refuses
as MLIR diagnostics, so each request installs a diagnostic handler of its
own and puts what it catches in the error — a context belongs to a request
here, and so does its handler.

Where in the query's life it is refused decides which call fails. A name
that resolves to nothing is DuckDB's refusal and arrives at
`GetFlightInfo`. Something Meld has no lowering for is only found when the
plan is compiled, so its schema is described happily and the refusal
arrives at `DoGet` instead. `test/refused.test` is both, and the query
after them answering.

This is only about queries. Corrupt storage and bugs still end the
process, as they do everywhere else in Meld, and should: a service that
carried on after those would be a service answering incorrectly.

## What is here now, and what it costs

* **A file is read once per query.** The rows are read for every query that
  reads the table, which is the first thing to fix if this is ever to be
  quick. It also means the fragment caches never hit: a fresh read is
  fresh Arrow buffers, and a fragment is recognised by the buffers its rows
  came out of, so nothing an earlier query laid out — or copied onto a card
  — is found again. The one thing in Meld that is *for* the query after
  this one is therefore doing nothing here.
* **No admission control.** `--jobs` is per query and defaults to one call
  per core, and queries here run side by side, so a busy service asks for
  more threads than the machine has. Left that way on purpose: a number
  picked out of the air would hide the missing piece rather than be it.
* **One result per query.** A Flight stream is one table, so a plan with
  two roots is refused rather than guessed at.
* **The whole answer is materialised** before any of it is sent, because
  `runPlan` answers with a table. Fine for the aggregations and sorts Meld
  is built for; a wide filter-project over something large will want the
  rows to leave as they are produced.
* **No Substrait endpoint.** `DoPutCommandSubstraitPlan` and its
  neighbours are the interesting door — a client that already has a
  Substrait plan could hand it straight over, with no SQL and no DuckDB in
  the path. Flight SQL carries the plan as serialized protobuf while
  [the importer](../meld-sql/lib/SubstraitImporter.cpp) reads the JSON
  encoding of it, which is what stands in the way: either the protos get
  linked and re-emitted as JSON, or the importer learns to read binary.

## Building

Built with Meld when `MELD_BUILD_APPS` is on, if Arrow Flight SQL is
installed. It is a component of Arrow an installation may not have, so a
build that cannot find it leaves this program out and says so — nothing
else needs it.

```console
$ ninja check-meld-server
```

Flight SQL ships no command line client here, so the tests bring their
own: `meld-flight-roundtrip` holds the service and a client in one process
and asks over a real socket, through both calls a query takes. It is a test
tool and no part of the application.

It will also ask a server that is already running, which is how the shipped
binary gets asked a question rather than only the library inside it:

```console
$ meld-server --table tpch.lineitem=lineitem.csv --port 38421 &
$ meld-flight-roundtrip --connect 38421 -c "SELECT count(*) FROM tpch.lineitem"
```
