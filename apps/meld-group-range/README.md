# meld-group-range: a group table Meld does not have

Meld keeps a grouped aggregation's running totals in a hash table in the
output buffers. This is a different one, written entirely outside Meld: a
table that addresses a dense key range directly, where the slot *is* the
key.

A plan grouping by an integer whose range the caller knows — a month, a
nation key, a bucket number — needs no hashing and no probing. The slot of
a key is `key - low`, found in two instructions, and two rows of the same
group reach the same slot without ever comparing keys.

It exists to be an example. Nothing in Meld mentions it, and Meld is built
and tested without it; what makes it reachable is a name. The tool under
`test/tools` registers it and asks for it by that name on the command line,
and Meld lowers and runs the plan through it.

## What it takes to be a group table

Three things, all registered under the one name `range`:

- **The emitted half** (`lib/RangeGroupTableKind.cpp`), a `GroupTableKind`.
  Meld asks it to write the code a row finds its slot with. Here that is a
  subtraction — the range is known when the table is registered, so `low`
  goes into the unit as a constant — followed by `meld_group_claim`, which
  is Meld's and is the same whatever chose the slot.
- **The storage** (`lib/RangeGroupTableStorage.cpp`, and
  `lib/RangeGroupTableDevice.cpp` for a card), a `GroupTableAllocator` and
  the `GroupTableStorage` it makes. Meld asks it for a table before a launch
  and for the groups afterwards. The two differ only in where the memory is.
- **How big it is** (the `GroupTableSizing` in the same file). The range
  says how many slots there are, so unlike a hash table this one is never
  resized and never runs out of room by accident.

Nothing here is compiled for the device. There is no need: the only code
this emits is arithmetic, and the one function it calls is in the runtime
Meld already compiles for both machines.

## What it does not do

One key, which has to be a non-negative integer inside the range, and
admitting no NULL. A plan asking for anything else is refused while it is
lowered, which is a thing a `GroupTableKind` is allowed to do.

The range is not guessed and never grows. A key outside it stops the
query, because a wider table would not be this table.
