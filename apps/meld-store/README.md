# meld-store

Holds the strings a dictionary-encoded column's codes stand for.

```console
$ meld-store --list
returnflag: 3 strings
linestatus: 2 strings
nation: 5 strings

$ meld-store --encode nation=CANADA
3

$ meld-store --decode nation=3
CANADA
```

## Why

A column drawn from a few hundred values and written out a few hundred million
times is better stored as the integer position of each value in a list of the
distinct ones. Grouping and joining then work on integers, and the strings are
needed to resolve a literal before the query and to name the answer's rows
after it.

Arrow's `dictionary<values: string, indices: int32>` says that per chunk, so
two chunks of one column may use two different lists and their codes are not
comparable — which is the property the encoding was for. Unifying them means
reading every string and rewriting every code, the work the encoding was
supposed to have already done.

So the codes and the strings are kept apart. The codes go in Arrow files as an
ordinary integer column, and the strings go here, once per *domain* rather than
per column, chunk or file. One thing assigned them, so they compare directly
across all three.

## What Meld knows

Four methods, from
[`meld/Execution/Dictionary.h`](../../include/meld/Execution/Dictionary.h):
the domain's name, how many strings it has, the code for a string, and the
string for a code. Where the answers come from is this application's business.

No array of the strings, and so no Arrow in the interface: handing a domain
over as an `arrow::StringArray` would commit every storage to holding it
contiguously in memory, and saves only a loop. No hash or version either — a
dictionary only grows, and a file written against an older one is still
correct, so `size` is the only check the two admit: every code in the file has
to be one the dictionary can reach.

## What is here now

No import, so no files to read: the strings are in
`lib/FixtureDictionary.cpp`, being TPC-H's `returnflag` and `linestatus` and a
few of its nations. Replacing them changes `FixtureStore::open` and nothing
above it.

| | |
| --- | --- |
| `lib/FixtureDictionary.cpp` | A dictionary built from a list of strings, and the lists this storage has |
| `tools/meld-store.cpp` | Asks a dictionary for a string's code and a code's string |

## Codes

`int32`, assigned in the order the strings were added and never reassigned, so
they are not sorted and cannot be made so. Ordering a domain is a separate
permutation over its strings.

`-1` is the code of a string the domain has never held. `encode` returns it
rather than failing, because a query naming an unknown string has an empty
answer rather than an error, and a code no column holds gets that out of the
comparison Meld already emits.

## Building and testing

Built with Meld when `MELD_BUILD_APPS` is on, which it is by default.

```console
$ ninja check-meld-store
```
