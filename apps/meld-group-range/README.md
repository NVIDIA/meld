# meld-group-range: a group table Meld does not have

Meld keeps a grouped aggregation's running totals in a hash table in the
output buffers. This is a different one, written entirely outside Meld: a
table that addresses a dense key range directly, where the slot *is* the
key.

A plan grouping by an integer column whose range is known — a month, a
nation key, a bucket number — needs no hashing and no probing. The slot of
a key is `key - low`, found in two instructions, and two rows of the same
group reach the same slot without ever comparing keys.

The range is a fact about a column, so it travels with the column: a bound
table's `range.low` and `range.slots` metadata is where this reads it. Two
dense columns of one table have their own ranges, and a query is sized from
whichever one it groups by.

It exists to be an example. Nothing in Meld mentions it, and Meld is built
and tested without it. The tool under `test/tools` registers it and hands
Meld `rangeGroupTableChooser`, which picks `range` for a group-by whose one
key reads a column with a range and `open-addressing` for every other.

## What it takes to be a group table

Three things, all registered under the one name `range`:

- **The emitted half** (`lib/RangeGroupTableKind.cpp`), a `GroupTableKind`.
  Meld asks it to write the code a row finds its slot with. Here that is a
  subtraction, followed by `meld_group_claim`, which is Meld's and is the
  same whatever chose the slot. `low` is read from the table the storage
  hands over rather than compiled in, so one unit runs over any range.
- **The storage** (`lib/RangeGroupTableStorage.cpp`, and
  `lib/RangeGroupTableDevice.cpp` for a card), a `GroupTableAllocator` and
  the `GroupTableStorage` it makes. Meld asks it for a table before a launch
  and for the groups afterwards. The two differ only in where the memory is.
- **How big it is** (the `GroupTableSizing` in the same file). The column's
  range says how many slots there are, so unlike a hash table this one is
  never resized and never runs out of room by accident.

Meld tells both halves which columns the unit groups by — the Arrow fields
they were read from, metadata and all — which is how the range reaches a
table that was registered knowing none.

Nothing here is compiled for the device. There is no need: the only code
this emits is arithmetic, and the one function it calls is in the runtime
Meld already compiles for both machines.

## What it does not do

One key, which has to be a non-negative integer inside the range. Its type may admit
NULL, as a column's often does while holding none, but a row whose key is
NULL stops the query the way a key outside the range does. The chooser
sends anything else to `open-addressing`.

The range is not guessed and never grows. A key outside the range stops the
query, because a wider table would not be this table.
