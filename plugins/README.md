# Meld's built-in implementations

The aggregates Meld knows, and the code a unit finds a group's slot with,
written against the public interfaces in `meld/Conversion` and
`meld/Execution` and registered by name.

The memory those slots are in is still in `lib/Execution`: the hash table
has a host half and a device half, and the device one cannot leave until a
device buffer is something outside Meld can be handed.

Nothing here is reached into. A driver calls `registerBuiltinLowering` and
`registerBuiltinExecution` and the registries answer to the names that
follow; the libraries above this directory never mention it.

That makes these replaceable: a program linking Meld can register its own
aggregate or its own kind of table and name it in a plan, and nothing here
has to change or be present. They sit outside `lib` to keep it honest —
what the two faces of a table can say to each other is only what the public
headers carry — and outside `apps` only because Meld's own tools need them
and `apps` is optional.
